"""Measure the live camera end to end, as the user sees it: dashboard in headless Chrome, press Start,
count the frames the browser actually displays, time to first frame, then the worker's own --profile numbers.

Runs on isolated copies (DB, prototypes, cache, live dir under --workdir); data/hitl.db and data/live are not touched.

    python scripts/profile_live.py --seconds 40                      # Mac camera (source 0)
    python scripts/profile_live.py --source data/annotations/ezyZip-2 --seconds 30
    python scripts/profile_live.py --worker-only --seconds 30        # no browser: worker --profile only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

OBSERVER_JS = r"""
(() => {
  if (window.__bl) return true;
  window.__bl = {changes: [], first: null};
  const seen = new WeakMap();
  const record = (img) => {
    if (!img || img.tagName !== 'IMG' || !img.src) return;
    const r = img.getBoundingClientRect();
    if (r.width < 300) return;                       // the live view only, not thumbnails
    if (seen.get(img) === img.src) return;
    seen.set(img, img.src);
    const t = performance.timeOrigin + performance.now();
    window.__bl.changes.push(t);
    if (window.__bl.first === null) window.__bl.first = t;
  };
  new MutationObserver((muts) => {
    for (const m of muts) {
      if (m.type === 'attributes') record(m.target);
      for (const n of m.addedNodes || []) {
        if (n.tagName === 'IMG') record(n);
        else if (n.querySelectorAll) n.querySelectorAll('img').forEach(record);
      }
    }
  }).observe(document.body, {subtree: true, childList: true, attributes: true, attributeFilter: ['src']});
  // MJPEG stream (<img id="v"> inside the components.html iframe): its src never changes, so sample its pixels
  // on every animation frame and count a new frame whenever they change
  const canvas = document.createElement('canvas'); canvas.width = 160; canvas.height = 90;
  const ctx = canvas.getContext('2d', {willReadFrequently: true});
  let last = null;
  window.__bl.stream = {changes: [], first: null, error: null};
  const tick = () => {
    for (const f of document.querySelectorAll('iframe')) {
      let doc = null;
      try { doc = f.contentDocument; } catch (e) { continue; }
      const img = doc && doc.getElementById('v');
      if (!img || !img.naturalWidth) continue;
      try {
        ctx.drawImage(img, 0, 0, 160, 90);
        const px = ctx.getImageData(0, 0, 160, 90).data;
        let h = 0;
        for (let i = 0; i < px.length; i += 7) h = (h * 31 + px[i]) | 0;
        if (h !== last) {
          last = h;
          const t = performance.timeOrigin + performance.now();
          window.__bl.stream.changes.push(t);
          if (window.__bl.stream.first === null) window.__bl.stream.first = t;
        }
      } catch (e) { window.__bl.stream.error = String(e); }
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  return true;
})()
"""


def click_js(selector: str, text: str) -> str:
    """Click the enabled button / tab whose text is exactly `text` (selector narrows the search)."""
    return (f"(() => {{ const hits = [...document.querySelectorAll({json.dumps(selector)})]"
            f".filter(e => e.textContent.trim() === {json.dumps(text)})"
            f".map(e => e.closest('button,[role=tab]') || e).filter(e => !e.disabled);"
            f" if (!hits.length) return null; hits[hits.length - 1].click(); return Date.now(); }})()")


class CDP:
    def __init__(self, ws):
        self.ws, self.n = ws, 0

    async def eval(self, expression: str):
        self.n += 1
        await self.ws.send(json.dumps({"id": self.n, "method": "Runtime.evaluate",
                                       "params": {"expression": expression, "returnByValue": True, "awaitPromise": True}}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self.n:
                return (msg.get("result") or {}).get("result", {}).get("value")

    async def wait_click(self, selector: str, text: str, timeout: float = 90):
        end = time.time() + timeout
        while time.time() < end:
            t = await self.eval(click_js(selector, text))
            if t:
                return t / 1000
            await asyncio.sleep(0.2)
        raise TimeoutError(f"no {selector} '{text}'")


def copy_state(work: Path, config: dict) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    db = work / "hitl.db"
    src = sqlite3.connect(ROOT / config["db_path"])
    dst = sqlite3.connect(db)
    src.backup(dst)                                    # consistent copy even while the DB is in use
    src.close(), dst.close()
    shutil.copytree(ROOT / config["prototypes_dir"], work / "prototypes", dirs_exist_ok=True)
    (work / "cache").mkdir(exist_ok=True)
    live = work / "live"
    if (ROOT / "data/live/background").exists():
        shutil.copytree(ROOT / "data/live/background", live / "background", dirs_exist_ok=True)
    (live / "profile").mkdir(parents=True, exist_ok=True)
    return {"BRICKLOOP_DB": str(db), "BRICKLOOP_PROTOTYPES": str(work / "prototypes"),
            "BRICKLOOP_CACHE": str(work / "cache"), "BRICKLOOP_LIVE_DIR": str(live), "BRICKLOOP_PROFILE": "1"}


def wait_http(url: str, timeout: float = 60) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    raise TimeoutError(url)


async def browser_run(args, env: dict) -> dict:
    import websockets

    port, cdp_port = args.port, args.cdp_port
    streamlit = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/dashboard.py", "--server.headless", "true",
                                  "--server.port", str(port), "--server.address", "127.0.0.1",
                                  "--browser.gatherUsageStats", "false"],
                                 cwd=ROOT, env={**os.environ, **env}, stdout=open(Path(env["BRICKLOOP_LIVE_DIR"]) / "streamlit.log", "w"),
                                 stderr=subprocess.STDOUT, start_new_session=True)
    chrome = None

    def launch(tag: str):
        proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={cdp_port}",
                                 f"--user-data-dir={Path(env['BRICKLOOP_LIVE_DIR']).parent / ('chrome_' + tag)}",
                                 "--window-size=1600,1300", "--no-first-run", "--remote-allow-origins=*",
                                 "--disable-background-timer-throttling", f"http://127.0.0.1:{port}/"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_http(f"http://127.0.0.1:{cdp_port}/json/version")
        targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json").read())
        return proc, next(t["webSocketDebuggerUrl"] for t in targets if t["type"] == "page")

    attached = None
    if args.attach:     # worker started here (analysis off: no DB writes, so the dashboard caches stay valid)
        live = Path(env["BRICKLOOP_LIVE_DIR"])
        attached = subprocess.Popen([sys.executable, "-m", "core.camera_worker", "--source", args.source, "--out", str(live),
                                     "--profile", "--analysis", "off"], cwd=ROOT,
                                    env={**os.environ, **env, "BRICKLOOP_T0": str(time.time())},
                                    stdout=open(live / "worker.log", "w"), stderr=subprocess.STDOUT)
        (live / "worker.pid").write_text(str(attached.pid))
    try:
        wait_http(f"http://127.0.0.1:{port}/healthz")
        # warm-up session: the dashboard's first run imports everything (slow); headless Chrome here quits
        # ~33 s after launch, so the measured session must start on a warm server
        # until one session renders the whole page (the Live camera tab's Start button) on the server's caches
        t_warm, ready, attempt = time.time(), False, 0
        while not ready and time.time() - t_warm < args.warm_timeout:
            attempt += 1
            chrome, ws_url = launch(f"warm{attempt}")
            t_session = time.time()
            try:
                async with websockets.connect(ws_url, max_size=None, ping_interval=None) as ws:
                    warm = CDP(ws)
                    while time.time() - t_session < 28:
                        await warm.eval(click_js("p,span,div,button", "Live camera"))   # tabs are lazy
                        if await warm.eval("[...document.querySelectorAll('p,button')].some(e => e.textContent.trim() === 'Start')"):
                            ready = True
                            break
                        await asyncio.sleep(0.5)
            except Exception:  # noqa: BLE001 - Chrome quit
                pass
            chrome.terminate()
            chrome.wait(10)
            print(f"[profile] warm-up session {attempt}: page {'complete after %.1f s' % (time.time() - t_session) if ready else 'still rendering'}"
                  f" ({time.time() - t_warm:.0f} s so far)", flush=True)
        if not ready:
            raise TimeoutError("dashboard never finished a full run during warm-up")
        chrome, ws_url = launch("measure")
        async with websockets.connect(ws_url, max_size=None, ping_interval=None) as ws:
            cdp = CDP(ws)
            await cdp.wait_click("p,span,div,button", "Live camera")
            await asyncio.sleep(2)
            if args.source != "0":
                await cdp.eval(f"""(() => {{ const i = [...document.querySelectorAll('input')].find(e =>
                    e.getAttribute('aria-label') === 'Source'); if (!i) return false;
                    const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                    set.call(i, {json.dumps(args.source)}); i.dispatchEvent(new Event('input', {{bubbles: true}}));
                    i.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Enter', bubbles: true}})); i.blur(); return true; }})()""")
                await asyncio.sleep(2)
            await cdp.eval(OBSERVER_JS)
            t_click = time.time() if args.attach else await cdp.wait_click("p,button", "Start")
            print(f"[profile] Start clicked; measuring {args.seconds} s in the browser", flush=True)
            data, end = "{}", time.time() + args.seconds
            while time.time() < end:                      # snapshot every second: Chrome may quit early
                try:
                    data = await cdp.eval("JSON.stringify(window.__bl)") or data
                except Exception:  # noqa: BLE001
                    print("[profile] headless Chrome quit; using the data collected so far", flush=True)
                    break
                await asyncio.sleep(1)
            try:
                if args.attach:
                    raise RuntimeError("attached worker: stop it directly")
                await cdp.wait_click("p,button", "Stop", timeout=5)
                await asyncio.sleep(4)
            except Exception:  # noqa: BLE001 - headless Chrome may already be gone: stop the worker directly
                (Path(env["BRICKLOOP_LIVE_DIR"]) / "stop.flag").touch()
        return {"t_click": t_click, **json.loads(data)}
    finally:
        stop = Path(env["BRICKLOOP_LIVE_DIR"]) / "stop.flag"
        if not stop.exists():
            stop.touch()                                   # make sure the worker ends
            time.sleep(4)
        for proc in (chrome, streamlit):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM) if proc is streamlit else proc.terminate()
                except OSError:
                    pass


def worker_only(args, env: dict) -> None:
    live = Path(env["BRICKLOOP_LIVE_DIR"])
    command = [sys.executable, "-m", "core.camera_worker", "--source", args.source, "--out", str(live), "--profile"]
    if not args.source.isdigit():
        command += ["--loop", "--max-fps", "15"]
    if args.blur_threshold is not None:
        command += ["--blur-threshold", str(args.blur_threshold)]
    proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **env, "BRICKLOOP_T0": str(time.time())},
                            stdout=open(live / "worker.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(args.seconds)
    (live / "stop.flag").touch()
    proc.wait(timeout=60)


def gaps_stats(times: list[float]) -> dict:
    if len(times) < 3:
        return {"n": len(times)}
    t = np.asarray(times)
    gaps = np.diff(t) * 1000
    span = t[-1] - t[0]
    return {"frames": len(t), "fps": round((len(t) - 1) / span, 2), "gap_mean_ms": round(float(gaps.mean()), 1),
            "gap_p95_ms": round(float(np.percentile(gaps, 95)), 1), "gap_max_ms": round(float(gaps.max()), 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0")
    ap.add_argument("--seconds", type=float, default=20,
                    help="browser measurement window (headless Chrome here quits ~33 s after launch)")
    ap.add_argument("--worker-only", action="store_true")
    ap.add_argument("--attach", action="store_true",
                    help="start the worker here (analysis off) and only watch the dashboard view: display fps of the "
                         "fragment without full-page reruns")
    ap.add_argument("--warm-timeout", type=float, default=600, help="s to wait for the dashboard's caches")
    ap.add_argument("--blur-threshold", type=float, help="--worker-only: override the key-frame blur gate")
    ap.add_argument("--port", type=int, default=8599)
    ap.add_argument("--cdp-port", type=int, default=9333)
    ap.add_argument("--workdir", type=Path, default=ROOT / "data/profile_runs" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = ap.parse_args()
    from core.config import load_config

    env = copy_state(args.workdir, load_config())
    live = Path(env["BRICKLOOP_LIVE_DIR"])
    browser = None
    if args.worker_only:
        worker_only(args, env)
    else:
        browser = asyncio.run(browser_run(args, env))
    report = {"workdir": str(args.workdir)}
    worker = json.loads((live / "profile/worker.json").read_text()) if (live / "profile/worker.json").exists() else {}
    report["worker"] = worker
    if browser:
        changes = [t / 1000 for t in browser["changes"]]
        t_click = browser["t_click"]
        report["browser"] = {
            "first_frame_after_start_s": round(changes[0] - t_click, 2) if changes else None,
            "worker_process_start_after_click_s": round(worker.get("t0", t_click) - t_click, 2) if worker else None,
            "all": gaps_stats(changes),
            "steady (after first 10 s of video)": gaps_stats([t for t in changes if changes and t >= changes[0] + 10]),
        }
        stream = browser.get("stream") or {}
        sframes = [t / 1000 for t in stream.get("changes", [])]
        if sframes or stream.get("error"):
            report["browser_stream"] = {
                "first_stream_frame_after_start_s": round(sframes[0] - t_click, 2) if sframes else None,
                "all": gaps_stats(sframes),
                "after first 5 s of video": gaps_stats([t for t in sframes if t >= sframes[0] + 5]) if sframes else {},
                "error": stream.get("error")}
        renders = [json.loads(l) for l in (live / "profile/display.jsonl").read_text().splitlines()] \
            if (live / "profile/display.jsonl").exists() else []
        if renders:
            r = np.asarray([x["render_ms"] for x in renders])
            frames = [x["frame"] for x in renders]
            report["dashboard_renders"] = {
                "renders": len(renders), "render_ms_mean": round(float(r.mean()), 1),
                "render_ms_p95": round(float(np.percentile(r, 95)), 1),
                "renders_per_s": round((len(renders) - 1) / max(renders[-1]["t"] - renders[0]["t"], 1e-6), 2),
                "repeated_frame_renders": sum(a == b for a, b in zip(frames, frames[1:])),
                "jpeg_kb_mean": round(float(np.mean([x["kb"] for x in renders])), 1)}
    out = live / "profile" / "report.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "worker"}, indent=1))
    from core.profiling import Profiler
    if worker:
        p = Profiler(enabled=True, t0=worker["t0"])
        print("\nworker startup timeline (s since the worker process started):")
        for m in worker["startup"]:
            print(f"  {m['t_s']:7.2f}  {m['event']}")
        for group, items in worker["groups"].items():
            print(f"{group}:")
            for name, st in items.items():
                print(f"  {name:48s} n {st['n']:5d}  mean {st.get('mean', 0):8.1f}  p95 {st.get('p95', 0):8.1f}  max {st.get('max', 0):8.1f}")
        print("counters:", worker.get("counters"))
        print("info:", {k: v for k, v in worker.get("info", {}).items()})
    print(f"\nfull report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
