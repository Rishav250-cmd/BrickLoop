"""BrickLoop belt controller: talks to the ESP8266 relay board over USB serial.

pip install pyserial

    belt = BeltController()        # finds the ESP8266 automatically (or BeltController("/dev/cu.usbserial-0001"))
    belt.allow_run()               # relay ON  -> belt allowed to run
    belt.feed()                    # call for every processed camera frame (watchdog)
    belt.stop("new part found")    # relay OFF -> drive input active -> belt stops
    belt.close()

While run is allowed AND feed() was called within `feed_timeout` s, a heartbeat is sent every 0.2 s. If the
camera freezes, the worker hangs or crashes, or the USB cable is unplugged, heartbeats stop and the ESP stops
the belt after 1 s by itself. Without feed() calls (feed_timeout=None, bench test) heartbeats are sent while
run is allowed, as before.

SimBeltController (config belt.port: "sim") has the same API and no hardware: it keeps state, counts heartbeats
and simulates the ESP's 1 s fail-safe, for tests and scripts/belt_demo.py.
"""
from __future__ import annotations

import threading
import time


class BeltController:
    simulated = False

    def __init__(self, port: str | None = None, baud: int = 115200, heartbeat_s: float = 0.2,
                 feed_timeout: float | None = None):
        import serial

        self.port = port or self.find_port()
        self.ser = serial.Serial(self.port, baud, timeout=0.05)
        time.sleep(2.0)                      # the ESP8266 resets when the port opens
        self.ser.reset_input_buffer()
        self.heartbeat_s = heartbeat_s
        self.feed_timeout = feed_timeout
        self.allowed = False
        self.last_state = "STOPPED"
        self.last_reason = "startup"
        self.last_feed = 0.0
        self.last_heartbeat = 0.0
        self.heartbeats = 0
        self.last_rx = 0.0
        self._write_lock = threading.Lock()
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def find_port() -> str:
        import serial.tools.list_ports

        for p in serial.tools.list_ports.comports():
            text = f"{p.device} {p.description} {p.manufacturer}".lower()
            if any(k in text for k in ("cp210", "silicon labs", "usbserial", "ch340", "wchusb")):
                return p.device
        ports = [p.device for p in serial.tools.list_ports.comports()]
        raise RuntimeError(f"ESP8266 not found. Ports seen: {ports}. "
                           "Check the USB cable (must be a data cable) and the CP210x driver.")

    def _send(self, cmd: bytes) -> None:
        with self._write_lock:
            self.ser.write(cmd)

    def feed(self) -> None:
        """Watchdog: a camera frame was processed just now."""
        self.last_feed = time.monotonic()

    def fed(self, now: float | None = None) -> bool:
        if self.feed_timeout is None:
            return True
        return (now or time.monotonic()) - self.last_feed <= self.feed_timeout

    def allow_run(self) -> None:
        self.allowed = True
        self._send(b"G")

    def stop(self, reason: str = "") -> None:
        self.allowed = False
        self.last_reason = reason or "stop"
        self._send(b"S")
        print(f"[belt] STOP: {self.last_reason}", flush=True)

    @property
    def connected(self) -> bool:
        return self.ser is not None and self.ser.is_open

    def status(self) -> dict:
        return {"port": self.port, "allowed": self.allowed, "esp_state": self.last_state, "reason": self.last_reason,
                "connected": self.connected, "heartbeats": self.heartbeats, "simulated": self.simulated,
                "fed": self.fed()}

    def _loop(self) -> None:
        next_beat = 0.0
        while not self._quit.is_set():
            now = time.monotonic()
            if self.allowed and now >= next_beat and self.fed(now):
                try:
                    self._send(b"H")
                except Exception as error:  # noqa: BLE001 - cable pulled: the ESP stops the belt by itself
                    print(f"[belt] heartbeat failed: {error}", flush=True)
                self.heartbeats += 1
                self.last_heartbeat = now
                next_beat = now + self.heartbeat_s
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except Exception:  # noqa: BLE001
                time.sleep(0.05)
                continue
            if line:
                self.last_rx = now
                if line.startswith("STATE"):
                    self.last_state = line.split()[1]
                print(f"[esp] {line}", flush=True)

    def close(self) -> None:
        try:
            self.stop("shutdown")
            time.sleep(0.1)
        finally:
            self._quit.set()
            self._thread.join(timeout=1)
            self.ser.close()


class SimBeltController:
    """No hardware: same API as BeltController. The simulated ESP stops the belt when no heartbeat came for
    `failsafe_s` while run was allowed (esp_state 'STOPPED', reason 'esp fail-safe')."""

    simulated = True

    def __init__(self, heartbeat_s: float = 0.2, feed_timeout: float | None = 0.5, failsafe_s: float = 1.0,
                 log=print, thread: bool = True):
        self.port = "sim"
        self.heartbeat_s, self.feed_timeout, self.failsafe_s = heartbeat_s, feed_timeout, failsafe_s
        self.allowed = False
        self.last_state = "STOPPED"
        self.last_reason = "startup"
        self.last_feed = 0.0
        self.last_heartbeat = 0.0
        self.heartbeats = 0
        self.commands: list[tuple[float, str, str]] = []     # (time, G/S, reason)
        self.esp_failsafe_trips = 0
        self.log = log
        self._quit = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sim-belt", daemon=True) if thread else None
        if self._thread:
            self._thread.start()

    connected = True

    def feed(self, now: float | None = None) -> None:
        self.last_feed = time.monotonic() if now is None else now

    def fed(self, now: float | None = None) -> bool:
        if self.feed_timeout is None:
            return True
        return (now or time.monotonic()) - self.last_feed <= self.feed_timeout

    def allow_run(self, now: float | None = None) -> None:
        self.allowed = True
        self.last_state = "RUN"
        self.last_heartbeat = time.monotonic() if now is None else now   # the ESP starts its 1 s timer on 'G'
        self.commands.append((time.time(), "G", ""))
        self.log("[belt-sim] RUN allowed")

    def stop(self, reason: str = "") -> None:
        self.allowed = False
        self.last_state = "STOPPED"
        self.last_reason = reason or "stop"
        self.commands.append((time.time(), "S", self.last_reason))
        self.log(f"[belt-sim] STOP: {self.last_reason}")

    def status(self) -> dict:
        return {"port": "sim", "allowed": self.allowed, "esp_state": self.last_state, "reason": self.last_reason,
                "connected": True, "heartbeats": self.heartbeats, "simulated": True, "fed": self.fed(),
                "esp_failsafe_trips": self.esp_failsafe_trips}

    def tick(self, now: float | None = None) -> None:
        """One step of the heartbeat thread + simulated ESP (tests call it directly)."""
        now = now if now is not None else time.monotonic()
        if self.allowed and self.fed(now) and now - self.last_heartbeat >= self.heartbeat_s:
            self.heartbeats += 1
            self.last_heartbeat = now
        if self.allowed and now - self.last_heartbeat > self.failsafe_s:
            self.allowed = False
            self.last_state = "STOPPED"
            self.last_reason = "esp fail-safe: no heartbeat"
            self.esp_failsafe_trips += 1
            self.log("[belt-sim] ESP fail-safe: no heartbeat for 1 s -> belt stopped")

    def _loop(self) -> None:
        while not self._quit.is_set():
            self.tick()
            time.sleep(0.05)

    def close(self) -> None:
        try:
            self.stop("shutdown")
        finally:
            self._quit.set()
            if self._thread:
                self._thread.join(timeout=1)


def make_belt(belt_config: dict, log=print):
    """BeltController for config belt.port ("" = auto-detect), SimBeltController for "sim"."""
    port = str(belt_config.get("port") or "").strip()
    feed_timeout = float(belt_config.get("feed_timeout_s", 0.5))
    if port.lower() == "sim":
        return SimBeltController(feed_timeout=feed_timeout, log=log)
    return BeltController(port or None, feed_timeout=feed_timeout)


if __name__ == "__main__":
    # Bench test:  python -m core.belt_controller   (no feed(): heartbeats while run is allowed)
    belt = BeltController()
    print(f"Connected on {belt.port}.  g = go, s = stop, ? = status, q = quit")
    try:
        while True:
            cmd = input("> ").strip().lower()
            if cmd == "g":
                belt.allow_run()
            elif cmd == "s":
                belt.stop("manual")
            elif cmd == "?":
                print(belt.status())
            elif cmd == "q":
                break
    finally:
        belt.close()
