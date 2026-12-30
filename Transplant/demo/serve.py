"""
The live demo: a chat page where you watch the transplant work.

    python demo/serve.py              opens http://127.0.0.1:8770 (needs the GPU; Qwen takes about 15 seconds to load)
    python demo/serve.py --record     saves the example messages to demo/data/recorded/, for the version without a GPU
"""
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

DEMO, PORT = os.path.dirname(os.path.abspath(__file__)), 8770
STATE = {"ready": False, "stage": "Starting", "since": time.time(), "error": None}
LOCK, BRAIN = threading.Lock(), []                     # one message at a time: there is one GPU

EXAMPLES = json.load(open(os.path.join(DEMO, "data", "examples.json"), encoding="utf-8"))      # the page reads the same file


def load():
    def stage(s):
        STATE.update(stage=s, since=time.time())
        print("  " + s, flush=True)
    try:
        from brain import Brain
        BRAIN.append(Brain(stage))
        for _ in BRAIN[0].ask("What is 2 + 2?", max_new=4):          # the first run is slow: get it over with
            pass
        STATE.update(ready=True, stage="Ready")
        print(f"  Ready: http://127.0.0.1:{PORT}   (Ctrl+C stops it)", flush=True)
    except Exception as e:                                            # shown on the page: otherwise it would wait for ever
        STATE.update(error=f"{type(e).__name__}: {e}")
        raise


class Page(SimpleHTTPRequestHandler):
    def __init__(self, *a):
        super().__init__(*a, directory=DEMO)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def answer(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/status":
            return self.answer(200, {**STATE, "since": round(time.time() - STATE["since"], 1)})
        super().do_GET()

    def do_POST(self):
        if self.path != "/ask" or self.headers.get("Origin", f"http://127.0.0.1:{PORT}") not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self.answer(403, {"error": "Only this page may ask."})
        if not STATE["ready"]:
            return self.answer(503, {"error": STATE["error"] or STATE["stage"]})
        try:
            q = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 5000)))
            text, calc = str(q["text"]).strip()[:400], q.get("calculator", "calculator_d4")
            off = [(int(l), int(k)) for l, k in q.get("off", [])]
            assert text and calc in ("calculator_d4", "calculator") and all(l in (1, 2) and 0 <= k < 512 for l, k in off)
        except (KeyError, ValueError, TypeError, AssertionError):
            return self.answer(400, {"error": "I could not read that message."})
        with LOCK:
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
            try:
                for ev in BRAIN[0].ask(text, bool(q.get("on", True)), calc, off):
                    self.wfile.write((json.dumps(ev) + "\n").encode()); self.wfile.flush()
            except (BrokenPipeError, ConnectionError):
                pass                                                  # the visitor asked something else
            except Exception as e:
                print(f"  {type(e).__name__}: {e}", flush=True)
                self.wfile.write((json.dumps({"type": "error", "error": str(e) if type(e).__name__ == "TooLong" else "Something went wrong while answering. Try again."}) + "\n").encode())


def record():
    from brain import Brain
    brain, folder = Brain(lambda s: print("  " + s, flush=True)), os.path.join(DEMO, "data", "recorded")
    os.makedirs(folder, exist_ok=True)
    for ex in EXAMPLES:
        for on in (True,) if ex.get("hidden") else (True, False):
            ev = list(brain.ask(ex["text"], on, ex.get("calculator", "calculator_d4"), ex.get("off", ())))
            for e in [e for e in ev if e["type"] == "word"][24:]:
                e.pop("frame", None)                                  # keeps the files small: the lights stop, the words go on
            path = os.path.join(folder, ex["key"] + ("" if on else "_off") + ".json")
            json.dump(ev, open(path, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
            t, d = ev[0], ev[-1]
            print(f"{os.path.basename(path):20s} {os.path.getsize(path) / 1e6:4.1f} MB  gate {t['gate']['score']:6.2f} {'open  ' if t['open'] else 'closed'} reply {t['reply']!s:6s} truth {t['truth']:6d} | alone right {d['alone_right']}: {d['alone'][:90]!r}", flush=True)


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Page)
        threading.Thread(target=load, daemon=True).start()
        print(f"The page is at http://127.0.0.1:{PORT}. It opens now; live answers start when Qwen is loaded.", flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(f"http://127.0.0.1:{PORT}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")
