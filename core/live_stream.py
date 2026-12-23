"""MJPEG stream of the live camera worker on 127.0.0.1, so the dashboard shows the video in an <img> tag
instead of re-running a Streamlit fragment per frame.

    GET /stream     multipart/x-mixed-replace MJPEG (one part per new annotated frame)
    GET /frame.jpg  latest annotated frame
    GET /status     latest status JSON (same content as <out>/latest/status.json)

Only binds to 127.0.0.1. No heavy imports: the server is up before the model is loaded.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BOUNDARY = "brickloopframe"


class StreamHub:
    """Latest JPEG + status, shared between the render loop (publisher) and the HTTP handlers (readers)."""

    def __init__(self):
        self._cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.status: dict = {}
        self.clients = 0
        self.sent = 0
        self.closed = False

    def publish(self, jpeg: bytes) -> None:
        with self._cond:
            self.jpeg = jpeg
            self.seq += 1
            self._cond.notify_all()

    def set_status(self, status: dict) -> None:
        self.status = status

    def wait(self, after: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        """Next frame with seq > after (or the current one after `timeout`)."""
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after or self.closed, timeout=timeout)
            return self.seq, self.jpeg

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()


def _handler(hub: StreamHub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):   # quiet: the worker log is for the camera
            pass

        def _headers(self, content_type: str, length: int | None = None):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Access-Control-Allow-Origin", "*")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        def do_GET(self):  # noqa: N802 - http.server API
            path = self.path.split("?", 1)[0]
            if path == "/status":
                body = json.dumps(hub.status).encode()
                self._headers("application/json", len(body))
                self.wfile.write(body)
            elif path == "/frame.jpg":
                if hub.jpeg is None:
                    self.send_error(503, "no frame yet")
                    return
                data = hub.jpeg
                self._headers("image/jpeg", len(data))
                self.wfile.write(data)
            elif path == "/stream":
                self._headers(f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                hub.clients += 1
                seq = 0
                try:
                    while not hub.closed:
                        seq, data = hub.wait(seq, timeout=1.0)
                        if data is None:
                            continue
                        self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                         f"Content-Length: {len(data)}\r\n\r\n".encode())
                        self.wfile.write(data)
                        self.wfile.write(b"\r\n")
                        hub.sent += 1
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass   # browser closed the tab / reloaded the <img>
                finally:
                    hub.clients -= 1
            else:
                self.send_error(404)

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # HTTPServer.server_bind calls socket.getfqdn() - a reverse DNS lookup that took ~3 s on macOS
        import socketserver
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name, self.server_port = host, port


class StreamServer:
    """ThreadingHTTPServer on 127.0.0.1:port in a daemon thread. port 0 = any free port; a busy port tries
    the next `tries` ports."""

    def __init__(self, hub: StreamHub, port: int = 8765, tries: int = 10, host: str = "127.0.0.1"):
        self.hub = hub
        last_error = None
        for candidate in ([0] if port == 0 else range(port, port + tries)):
            try:
                self.httpd = _Server((host, candidate), _handler(hub))
                break
            except OSError as error:
                last_error = error
        else:
            raise OSError(f"no free port in {port}..{port + tries - 1}: {last_error}")
        self.httpd.daemon_threads = True
        self.port = int(self.httpd.server_address[1])
        self.url = f"http://{host}:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2},
                                       name="mjpeg", daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.hub.close()
        self.httpd.shutdown()
        self.httpd.server_close()


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) != 0


def wait_for(predicate, timeout: float, step: float = 0.05) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(step)
    return predicate()
