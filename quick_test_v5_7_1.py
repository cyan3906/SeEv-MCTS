#!/usr/bin/env python
"""Quick test of v5.7.1 interactive verification on AIME problem 1."""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Use the exact same approach as the successful v5.7 run
os.system("""
cd D:/New_AS_project_latest/SeEv-MCTS-dev/SeEv-MCTS-dev && \
python -u scripts/run_v5_7_aime2026.py \
  --model xop3qwen30b \
  --rollouts 1 \
  --workers 1 \
  --max-concurrency 2 \
  --problem-ids 1 \
  --output-dir newoutputs/aime2026_vpw_v5_7_1_interactive_p1_test
""")
