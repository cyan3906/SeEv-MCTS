#!/usr/bin/env bash
set -u
run_one() {
  name="$1"
  input="$2"
  log="run_logs/v5_smoke_${name}.log"
  out="newoutput/mctsv8_vpw_v5_smoke/${name}"
  echo "START $name $(date -Is)" | tee "$log"
  /home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python -u inference.py \
    data=math500 \
    llm.name=Qwen2.5-1.5B-Instruct \
    llm.path=/home/jncsnlp4/SSD2/model/Qwen2.5-1.5B-Instruct \
    'llm.base_url=[http://127.0.0.1:8011/v1]' \
    llm.max_num_seqs=4 \
    prompt_method=mctsv8_vpw_v5 \
    prompt_method.mcts_rollouts=1 \
    data.input_file="$input" \
    data.max_samples=1 \
    desc="v5_smoke_${name}" \
    hydra.run.dir="$out" >> "$log" 2>&1
  code=$?
  echo "END $name exit=$code $(date -Is)" | tee -a "$log"
}
run_one math500_level4 /home/jncsnlp4/SSD2/ZJJ/VReST/data/MATH/math500_level4.json
run_one aime2026 /home/jncsnlp4/SSD2/ZJJ/VReST/data/AIME2026/test_all.json
run_one gsm8khard_100 /home/jncsnlp4/SSD2/ZJJ/VReST/data/GSM8KHARD/test_seed42_n300_correct50_incorrect50.json
echo "ALL_DONE $(date -Is)"
