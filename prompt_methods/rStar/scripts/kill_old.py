import psutil
import sys

killed = 0
for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        cmdline = proc.info.get('cmdline') or []
        if 'python' in proc.info['name'].lower() and any('do_generate.py' in str(c) for c in cmdline):
            print(f"Killing PID {proc.info['pid']}: {' '.join(cmdline[:3])}")
            proc.kill()
            killed += 1
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

print(f"\nKilled {killed} processes")
