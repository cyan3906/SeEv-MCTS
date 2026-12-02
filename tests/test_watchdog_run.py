import subprocess
import sys
import textwrap
from pathlib import Path

WATCHDOG = Path(__file__).resolve().parent.parent / "scripts" / "watchdog_run.py"


def run_watchdog(tmp_path, child_source, extra=(), timeout=60):
    child = tmp_path / "child.py"
    child.write_text(textwrap.dedent(child_source), encoding="utf-8")
    cmd = [
        sys.executable, str(WATCHDOG),
        "--done-file", str(tmp_path / "summary.json"),
        "--progress-file", str(tmp_path / "results.jsonl"),
        "--child-log", str(tmp_path / "run.log"),
        "--log", str(tmp_path / "watchdog.log"),
        "--restart-delay", "0.2", "--poll-seconds", "0.1", *extra,
        "--", sys.executable, str(child),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=tmp_path)
    log = (tmp_path / "watchdog.log").read_text(encoding="utf-8")
    return proc.returncode, log


def test_restarts_a_crashing_child_until_the_done_file_appears(tmp_path):
    code, log = run_watchdog(tmp_path, f"""
        import sys
        from pathlib import Path
        d = Path({str(tmp_path)!r})
        rows = (d / "results.jsonl")
        n = len(rows.read_text().splitlines()) if rows.exists() else 0
        with open(rows, "a") as f:
            f.write('{{"id": %d}}\\n' % n)
        if n >= 2:
            (d / "summary.json").write_text("{{}}")
            sys.exit(0)
        sys.exit(1)  # simulate a crash after making progress
    """)

    assert code == 0
    assert log.count("launch #") == 3
    assert "finished" in log
    assert (tmp_path / "results.jsonl").read_text().count("\n") == 3


def test_gives_up_when_the_child_never_makes_progress(tmp_path):
    code, log = run_watchdog(tmp_path, "import sys; sys.exit(1)", extra=("--max-stalled", "3"))

    assert code == 1
    assert log.count("launch #") == 3
    assert "giving up" in log


def test_kills_and_restarts_a_hung_child(tmp_path):
    code, log = run_watchdog(tmp_path, f"""
        import sys, time
        from pathlib import Path
        d = Path({str(tmp_path)!r})
        marker = d / "hung_once"
        if not marker.exists():
            marker.write_text("x")
            (d / "results.jsonl").write_text('{{"id": 0}}\\n')
            time.sleep(600)          # hang without writing anything
        (d / "summary.json").write_text("{{}}")
    """, extra=("--stall-seconds", "1.5"))

    assert code == 0
    assert "killing hung child" in log
    assert log.count("launch #") == 2


def test_exits_immediately_when_already_done(tmp_path):
    (tmp_path / "summary.json").write_text("{}")

    code, log = run_watchdog(tmp_path, "raise SystemExit('must not run')")

    assert code == 0
    assert "launch #" not in log


def test_second_watchdog_with_a_live_lock_refuses_to_start(tmp_path):
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / "watchdog.log.lock").write_text(str(holder.pid))

        code, log = run_watchdog(tmp_path, "raise SystemExit('must not run')")

        assert code == 3
        assert "another watchdog" in log
    finally:
        holder.kill()
