"""Keep a long, resumable job alive: restart it whenever it dies, until the done-file exists.

    python scripts/watchdog_run.py --done-file OUT/summary.json --progress-file OUT/results.jsonl \
        --child-log OUT/run.log --log OUT/watchdog.log -- python -u scripts/run_vpw_gsm8k.py ...

Behaviour
  * exits 0 as soon as --done-file exists (also before starting anything);
  * restarts the child after any exit that did not produce the done-file, waiting --restart-delay s;
  * gives up (exit 1) after --max-stalled consecutive runs that added no line to --progress-file,
    so a question that always crashes cannot loop forever;
  * kills and restarts a child whose --child-log has not been written for --stall-seconds (hang);
  * refuses to start a second watchdog for the same --lock (exit 3);
  * asks Windows not to idle-sleep while it runs (released on exit).
The child must be resumable by itself (run_vpw_gsm8k.py skips finished questions).
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(handle)
    return bool(ok) and code.value == 259  # STILL_ACTIVE


def _kill_tree(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _lines(path):
    try:
        with open(path, "rb") as handle:
            return sum(1 for line in handle if line.strip())
    except FileNotFoundError:
        return 0


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except FileNotFoundError:
        return 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--done-file", required=True)
    parser.add_argument("--progress-file", required=True)
    parser.add_argument("--child-log", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--lock", default=None)
    parser.add_argument("--restart-delay", type=float, default=30)
    parser.add_argument("--max-stalled", type=int, default=8)
    parser.add_argument("--stall-seconds", type=float, default=1200)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing child command after --")

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message):
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(time.strftime("%m-%d %H:%M:%S ") + message + "\n")

    lock = Path(args.lock or str(log_path) + ".lock")
    if lock.exists():
        try:
            other = int(lock.read_text().strip() or 0)
        except ValueError:
            other = 0
        if other and other != os.getpid() and _pid_alive(other):
            log(f"another watchdog (pid {other}) is running; exiting")
            return 3
    lock.write_text(str(os.getpid()))

    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    # low-memory friendly: one BLAS thread means a much smaller start-up allocation
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    stalled, launches = 0, 0
    log(f"watchdog started pid={os.getpid()} command={' '.join(command)}")
    try:
        while True:
            if Path(args.done_file).exists():
                log("done-file exists -> finished")
                return 0
            before = _lines(args.progress_file)
            launches += 1
            with open(args.child_log, "ab") as child_log:
                child_log.write(f"\n=== watchdog launch #{launches} at {time.strftime('%m-%d %H:%M:%S')} ===\n".encode())
                child = subprocess.Popen(command, stdout=child_log, stderr=subprocess.STDOUT,
                                         env=env, creationflags=flags)
            log(f"launch #{launches}: child pid {child.pid}, {before} progress lines before")
            reason = None
            while child.poll() is None:
                time.sleep(args.poll_seconds)
                if Path(args.done_file).exists():
                    break
                idle = time.time() - max(_mtime(args.child_log), _mtime(args.progress_file))
                if idle > args.stall_seconds:
                    reason = f"no output for {idle:.0f}s -> killing hung child"
                    log(reason)
                    _kill_tree(child.pid)
                    break
            code = child.wait()
            after = _lines(args.progress_file)
            log(f"child exited code={code}{' (' + reason + ')' if reason else ''}; progress lines {before} -> {after}")
            if Path(args.done_file).exists():
                log("done-file exists -> finished")
                return 0
            stalled = 0 if after > before else stalled + 1
            if stalled >= args.max_stalled:
                log(f"giving up: {stalled} consecutive runs without progress")
                return 1
            time.sleep(args.restart_delay)
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        try:
            if lock.read_text().strip() == str(os.getpid()):
                lock.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
