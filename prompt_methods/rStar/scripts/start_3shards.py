# Start 3 parallel Python processes for AIME2026, questions 0-29, 10 questions per process
# Each process uses QWEN30B_MAX_CONCURRENCY=2, so total 3*2=6 concurrent API requests
import os
import subprocess
import sys

os.chdir(r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\prompt_methods\rStar')

outdir = r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_rstar_qwen30b_r8'
logdir = r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\logs'

os.makedirs(outdir, exist_ok=True)
os.makedirs(logdir, exist_ok=True)

# Kill old processes
import signal
for proc in list(globals().get('_running_procs', [])):
    try:
        proc.kill()
    except:
        pass

# 3 shards: [0,10), [10,20), [20,30)
_running_procs = []
for shard in range(3):
    start = shard * 10
    end = start + 10

    logfile = os.path.join(logdir, f'aime2026_rstar_qwen30b_r8_shard{shard}.log')

    cmd = [
        sys.executable, 'run_src/do_generate.py',
        '--dataset_name', 'MATH',
        '--test_json_filename', 'aime2026',
        '--model_ckpt', 'xop3qwen30b',
        '--api', 'qwen30b',
        '--temperature', '0.7',
        '--num_rollouts', '8',
        '--save_tree',
        '--start_idx', str(start),
        '--end_idx', str(end),
        '--output_dir', outdir,
    ]

    env = os.environ.copy()
    env['QWEN30B_MAX_CONCURRENCY'] = '2'  # 3 shards * 2 concurrency = 6 total
    env['PYTHONUNBUFFERED'] = '1'

    with open(logfile, 'w') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        _running_procs.append(proc)

    print(f'Started shard {shard} (questions {start}-{end-1}, PID {proc.pid})')

print(f'\nAll 3 shards started (each with concurrency=2, total 6 concurrent API requests)')
print(f'Output dir: {outdir}')
print(f'Logs: {logdir}\\aime2026_rstar_qwen30b_r8_shard*.log')
print('\nPIDs:', [p.pid for p in _running_procs])
