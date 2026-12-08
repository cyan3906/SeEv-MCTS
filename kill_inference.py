#!/usr/bin/env python3
"""Kill running inference processes."""
import psutil
import sys

killed = []
for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        cmdline = proc.info.get('cmdline') or []
        cmdline_str = ' '.join(cmdline)
        if 'run_v5_5_math500_level5.py' in cmdline_str:
            print(f"Killing process {proc.info['pid']}: {proc.info['name']}")
            proc.kill()
            killed.append(proc.info['pid'])
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

if killed:
    print(f"Killed {len(killed)} processes: {killed}")
else:
    print("No matching processes found")
