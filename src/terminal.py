"""Terminal tools embedded in ada. Python 3.9+ standard library only."""
import argparse
import collections
import contextlib
import json
import os
from pathlib import Path
import shlex
import signal
import statistics
import subprocess as sp
import sys
import threading
import time
import urllib.request

EXE, MODE = sys.argv[1:3]
parser = argparse.ArgumentParser(prog="ada " + MODE)
parser.add_argument("model", type=Path)
parser.add_argument("--ple", type=Path)
parser.add_argument("--context", type=int, default=os.getenv("ADA_CONTEXT", "32768"))
parser.add_argument("--port", type=int, default=8096, help="loopback port for serving")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--tokens", type=int, default=256)
parser.add_argument("--prompt-file", type=Path, help="representative UTF-8 prompt")
parser.add_argument("--json", type=Path, help="new file for measurements and recommendation")
args = parser.parse_args(sys.argv[3:])
for path in (args.model, args.ple, args.prompt_file):
    if path and not path.is_file():
        parser.error(f"file not found: {path}")
if not (256 <= args.context <= 262144 and 0 < args.port <= 65535 and
        0 < args.tokens < args.context and args.rounds > 0):
    parser.error("check context (256..262144), port, rounds and output budget")
if args.json and args.json.exists():
    parser.error("choose a new report path")
profiles = {
    "auto": {},
    "plain": {"ADA_MTP": "0"},
    "arena": {"ADA_PROMPT_ARENA": "1"},
    "depth2": {"ADA_MTP_DRAFTS": "2"},
}
logs = collections.deque(maxlen=150)
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def command(profile, port):
    common = {"ADA_CONTEXT": str(args.context), "ADA_MTP": "1",
              "ADA_PROMPT_ARENA": "0", **profiles[profile]}
    cmd = [EXE, "serve", str(args.model.resolve()), f"127.0.0.1:{port}"]
    if args.ple:
        cmd += ["--ple", str(args.ple.resolve())]
    return common, cmd


def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()


def spawn(cmd, settings, callback):
    p = sp.Popen(cmd, env={**os.environ, **settings}, stdout=sp.PIPE,
                 stderr=sp.STDOUT, text=True, errors="replace")

    def pump():
        with p.stdout:
            for line in p.stdout:
                callback(line.rstrip())

    threading.Thread(target=pump, daemon=True).start()
    return p


@contextlib.contextmanager
def server(profile):
    settings, cmd = command(profile, 0)
    ready = threading.Event()
    address = []
    logs.clear()

    def receive(line):
        logs.append(line)
        if line.startswith("listening on http://127.0.0.1:"):
            address.append(line.split()[-1])
            ready.set()

    p = spawn(cmd, dict(settings, ADA_FREEZE_PROFILE="1", ADA_NO_SNAPSHOT_FILE="1"), receive)
    try:
        deadline = time.monotonic() + 300
        while not ready.wait(.2):
            if p.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("startup failed: " + " | ".join(list(logs)[-3:]))
        yield address[0]
    finally:
        stop(p)


def measure(profile, prompt):
    with server(profile) as url:
        with http.open(url + "/v1/models", timeout=10) as r:
            mtp = any(x["id"] == "qwen4-ada-mtp" for x in json.load(r)["data"])
        if profile == "depth2" and not mtp:
            raise ValueError("native MTP unavailable")
        body = {"model": "qwen4-ada-mtp" if mtp else "qwen4-ada",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": args.tokens, "stream": True}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        first = metrics = None
        start = time.monotonic()
        with http.open(req, timeout=900) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                if first is None and event["choices"][0]["delta"].get("content"):
                    first = time.monotonic() - start
                if "timings" in event:
                    metrics = event["timings"]
        wall = time.monotonic() - start
        if not metrics or first is None or metrics["predicted_n"] < min(16, args.tokens):
            raise ValueError("incomplete or too short to rank")
        return dict(profile=profile, mtp=mtp, ttft=first, wall=wall, **metrics)


def tune():
    prompt = args.prompt_file.read_text(encoding="utf8") if args.prompt_file else (
        "Read these numbered rows and then implement the requested module.\n" +
        "".join(f"row {i} value {i*37%997}\n" for i in range(min(320, (args.context-args.tokens)//14))) +
        "Write a complete Python module with a trie, an LRU cache, a binary heap and unit tests.")
    results = collections.defaultdict(list)
    failed = {}
    print("Cold prompts | greedy | fresh process per trial | server startup excluded", flush=True)
    for i in range(args.rounds):
        for name in list(profiles)[::1 if i % 2 == 0 else -1]:
            if name in failed:
                continue
            print(f"{i+1}/{args.rounds}  {name:<7} loading", flush=True)
            try:
                m = measure(name, prompt)
            except (ValueError, OSError, RuntimeError, KeyError) as e:
                failed[name] = str(e)
                print(name, "skipped:", e, flush=True)
                continue
            results[name].append(m)
            print(f"{name:<7} {'MTP' if m['mtp'] else 'plain'}  {m['prompt_n']}/{m['predicted_n']} tokens"
                  f"  prefill {m['prompt_per_second']:.1f}  decode {m['predicted_per_second']:.1f} tok/s"
                  f"  TTFT {m['ttft']:.2f}s  wall {m['wall']:.2f}s", flush=True)
    scores = {}
    for name, rows in results.items():
        if len(rows) == args.rounds:
            scores[name] = statistics.median(
                x["ttft"] + (args.tokens-1)/x["predicted_per_second"] for x in rows)
    if not scores:
        raise SystemExit("No complete profile. Check context, memory and model compatibility.")
    print(f"Estimated time for {args.tokens} output tokens (median)")
    for name in sorted(scores, key=scores.get):
        print(f"{name:<7} {scores[name]:.3f}s")
    best = min(scores, key=scores.get)
    if scores.get("auto", float("inf")) <= scores[best]*1.02:
        best = "auto"
    settings, cmd = command(best, args.port)
    launch = shlex.join(["env", *[f"{k}={v}" for k, v in settings.items()], *cmd])
    print(launch)
    print("Recommendation (prefer auto within 2%):", best, flush=True)
    if args.json:
        with args.json.open("x") as out:
            json.dump(dict(context=args.context, tokens=args.tokens, trials=results, failed=failed,
                           estimated_seconds=scores, recommended=best, command=launch), out, indent=2)


def ui(screen):
    import curses
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    screen.timeout(250)
    accent = curses.A_BOLD
    if curses.has_colors():
        curses.start_color()
        curses.init_pair(1, curses.COLOR_CYAN, curses.COLOR_BLACK)
        accent |= curses.color_pair(1)
    p = None
    profile = "auto"
    state = "Idle"
    recommendation = None
    contexts = sorted({args.context, 32768, 65536, 131072, 262144})
    try:
        while True:
            if p and p.poll() is not None:
                if state == "Tuning" and p.returncode == 0:
                    recommendation = next((s.split()[-1] for s in reversed(logs.copy())
                                           if s.startswith("Recommendation (")), None)
                state = f"Exited ({p.returncode})"
                p = None
            lines = logs.copy()
            if state == "Starting" and any(x.startswith("listening on ") for x in lines):
                state = "Serving"
            screen.erase()
            h, w = screen.getmaxyx()

            def row(y, text, style=0):
                if 0 <= y < h and w > 3:
                    with contextlib.suppress(curses.error):
                        screen.addnstr(y, 1, "".join(c if c.isprintable() else " " for c in text), w-2, style)

            row(0, "ADA   /   QWEN4     " + state, accent)
            row(1, args.model.name)
            row(3, f"Context {args.context:,}    Profile {profile}    http://127.0.0.1:{args.port}/v1")
            row(4, "Client model   " + ("qwen4-ada" if profile == "plain" else "qwen4-ada-mtp (if available)"))
            row(6, next((l for l in reversed(lines) if l.startswith("ada |")), "Waiting for inference"), accent)
            if recommendation in profiles and not p:
                row(7, f"[A] Select recommended profile: {recommendation}", accent)
            row(8, "ACTIVITY", accent)
            for y, line in enumerate(list(lines)[-max(1,h-12):], 9):
                row(y, line)
            row(h-2, "[X] Stop    [Q] Quit" if p else "[S] Serve  [B] Tune  [D] Doctor  [C] Context  [P] Profile  [Q] Quit", accent)
            screen.refresh()
            key = screen.getch()
            if key in (ord('q'), ord('Q')):
                break
            if p:
                if key in (ord('x'), ord('X')):
                    stop(p)
                    state, p = "Stopped", None
                continue
            if key in (ord('a'), ord('A')) and recommendation in profiles:
                profile = recommendation
            elif key in (ord('c'), ord('C')):
                recommendation = None
                args.context = contexts[(contexts.index(args.context)+1) % len(contexts)]
            elif key in (ord('p'), ord('P')):
                names = list(profiles)
                profile = names[(names.index(profile)+1) % len(names)]
            elif key in map(ord, "sSbBdD"):
                logs.clear()
                settings, cmd = command(profile, args.port)
                if key in map(ord, "bB"):
                    recommendation = None
                    state = "Tuning"
                    cmd = [EXE, "tune", *sys.argv[3:], "--context", str(args.context)]
                    settings = {}
                elif key in map(ord, "dD"):
                    state = "Doctor"
                    cmd = [EXE, "doctor", cmd[2], *cmd[4:]]
                else:
                    state = "Starting"
                p = spawn(cmd, settings, logs.append)
    finally:
        stop(p)


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        if MODE == "tune":
            tune()
        else:
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise SystemExit("ada tui requires an interactive terminal")
            import curses
            curses.wrapper(ui)
    except KeyboardInterrupt:
        raise SystemExit(130)
