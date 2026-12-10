# Start 5 parallel Python processes for AIME2026, questions 0-29, 6 questions per process
import os
import subprocess
import sys

os.chdir(r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\prompt_methods\rStar')

outdir = r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\newoutputs\aime2026_rstar_qwen30b_r8'
logdir = r'D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\logs'

os.makedirs(outdir, exist_ok=True)
os.makedirs(logdir, exist_ok=True)

# 5 shards: [0,6), [6,12), [12,18), [18,24), [24,30)
procs = []
for shard in range(5):
    start = shard * 6
    end = start + 6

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
    env['QWEN30B_MAX_CONCURRENCY'] = '6'
    env['PYTHONUNBUFFERED'] = '1'

    with open(logfile, 'w') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        procs.append((shard, start, end, proc))

    print(f'Started shard {shard} (questions {start}-{end-1}, PID {proc.pid})')

print(f'\nAll 5 shards started')
print(f'Output dir: {outdir}')
print(f'Logs: {logdir}\\aime2026_rstar_qwen30b_r8_shard*.log')
print('\nPIDs:', [p[3].pid for p in procs])
