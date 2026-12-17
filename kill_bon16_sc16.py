import psutil
import sys

target_script = "run_bon16_sc16_amc23.py"
killed = False

for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        if proc.info['name'] == 'python.exe':
            cmdline = proc.info['cmdline']
            if cmdline and any(target_script in arg for arg in cmdline):
                print(f"找到进程 PID: {proc.info['pid']}")
                print(f"命令行: {' '.join(cmdline)}")
                proc.terminate()
                print(f"已终止进程 PID: {proc.info['pid']}")
                killed = True
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

if not killed:
    print(f"未找到运行 {target_script} 的进程")
    sys.exit(1)
else:
    print("成功终止实验进程")
