"""Generation entry point for API-backed models (no torch / vllm needed).

inference.py imports torch and vllm at module level, so it cannot start on a machine that only
has the API dependencies. This script does what `inference.py mode=generate` does for the
`mctsv8_vpw_v3` + `llm=deepseek` pair and reuses utils.generate unchanged.

    python -I scripts/run_generate_api.py data=math500_level5 llm=deepseek \
        prompt_method=mctsv8_vpw_v3 prompt_method.mcts_rollouts=6 \
        output_root=<dir> desc=<tag> data.max_samples=2
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # data / id-file paths in configs/data are relative to the repo root

import hydra  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from mllms.deepseek_model import DeepSeek_Model  # noqa: E402
from prompt_methods.mctsv8_vpw_v3.chartqa_mcts import mcts_forward_vpw_v3  # noqa: E402
from utils.generate import generate  # noqa: E402


class ApiV3Model:
    """Minimal stand-in for mllms.base_models.Model: same get_response contract."""

    def __init__(self, cfg):
        if cfg.prompt_method.name != "mctsv8_vpw_v3":
            raise ValueError("run_generate_api.py only supports prompt_method=mctsv8_vpw_v3")
        if cfg.llm.name != "deepseek":
            raise ValueError("run_generate_api.py only supports llm=deepseek")
        self.cfg = cfg
        self.prompt_cfg = cfg.prompt_method
        self.model = DeepSeek_Model(cfg.llm, cfg)
        self.embedding_model = None

    def get_response(self, input_text, image_path, is_pkl=False, tree_save_path=None):
        return mcts_forward_vpw_v3(
            input_text,
            image_path,
            is_pkl,
            tree_save_path,
            self.model,
            self.cfg,
            embedding_model=self.embedding_model,
        )


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    OmegaConf.set_struct(cfg, False)
    output_dir = HydraConfig.get().runtime.output_dir
    cfg.output_dir = output_dir
    Path(output_dir, "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8")
    print(f"Output directory: {output_dir}")
    generate(cfg, ApiV3Model(cfg))


if __name__ == "__main__":
    main()
