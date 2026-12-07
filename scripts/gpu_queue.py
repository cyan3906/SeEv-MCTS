#!/usr/bin/env python3

import argparse
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Task:
    name: str
    data_config: str
    prompt_method: str
    input_override: str
    desc: str
    log_name: str
    llm_config: str = "qwen25vl_7b"
    extra_overrides: tuple[str, ...] = ()
    output_dir: str | None = None
    require_empty_output_dir: bool = False


@dataclass(frozen=True)
class GpuState:
    index: int
    memory_used_mb: int
    utilization: int


@dataclass
class RunningTask:
    task: Task
    gpu_index: int
    process: subprocess.Popen
    log_handle: object


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXECUTABLE = Path("/home/jncsnlp4/anaconda3/envs/rstar_zjj/bin/python")
TARGET_GPU_INDEX = 0


def default_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvision",
            data_config="custom_mathvision",
            prompt_method="mctsv8_a",
            input_override=(
                "data.run_file="
                f"{project_root}/data/Test/mathvision/"
                "generated_mathvision_qwen2_correct50_incorrect50.json"
            ),
            desc="mathvision_qwen2_correct50_incorrect50",
            log_name="mathvision_mctsv8_a_qwen25vl_100.log",
        ),
        Task(
            name="charxiv",
            data_config="custom_charxiv",
            prompt_method="mctsv8_a",
            input_override=(
                "data.input_file="
                f"{project_root}/data/Test/charxiv/"
                "generated_charxiv_qwen2_correct100_incorrect100.json"
            ),
            desc="charxiv_qwen2_correct100_incorrect100",
            log_name="charxiv_mctsv8_a_qwen25vl_200.log",
        ),
    ]


def mathvista_experiment_tasks(project_root=PROJECT_ROOT):
    input_override = (
        "data.input_file="
        f"{project_root}/data/Test/mathvista/"
        "generated_mathvista_qwen2_correct100_incorrect100.json"
    )
    return [
        Task(
            name="mathvista_prune_t08",
            data_config="mathvista",
            prompt_method="mctsv8_b",
            input_override=input_override,
            desc="mathvista_qwen2_correct100_incorrect100_prune_t08",
            log_name="mathvista_mctsv8_b_prune_t08_qwen25vl_200.log",
        ),
        Task(
            name="mathvista_prune_p3pro_t08",
            data_config="mathvista",
            prompt_method="mctsv8_c",
            input_override=input_override,
            desc="mathvista_qwen2_correct100_incorrect100_prune_p3pro_t08",
            log_name="mathvista_mctsv8_c_prune_p3pro_t08_qwen25vl_200.log",
        ),
    ]


def math500_vpw_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="math500_vpw",
            data_config="math500",
            prompt_method="mctsv8_vpw",
            input_override=(
                "data.input_file="
                "/home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json"
            ),
            desc="math500_qwen25_7b_vpw_rollout8",
            log_name="math500_qwen25_7b_mctsv8_vpw_rollout8.log",
            llm_config="qwen25_7b",
        )
    ]


def math500_vpw_smoke_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="math500_vpw_smoke",
            data_config="math500",
            prompt_method="mctsv8_vpw",
            input_override="data.max_samples=1",
            desc="math500_qwen25_7b_vpw_rollout8_smoke",
            log_name="math500_qwen25_7b_mctsv8_vpw_rollout8_smoke.log",
            llm_config="qwen25_7b",
        )
    ]


def mathvision_vpw_rescoring_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvision_vpw_rescoring_rollout10",
            data_config="mathvision",
            prompt_method="mctsv8_vpw_rescoring",
            input_override="prompt_method.mcts_rollouts=10",
            desc="mathvision_qwen25vl_mctsv8_vpw_rescoring_rollout10",
            log_name="mathvision_qwen25vl_mctsv8_vpw_rescoring_rollout10.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root / "newoutput" / "mctsv8_vpw_rescoring" / "mathvision"
            ),
        )
    ]


def mathvista_vpw_rescoring_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvista_vpw_rescoring_rollout8",
            data_config="mathvista",
            prompt_method="mctsv8_vpw_rescoring",
            input_override="prompt_method.mcts_rollouts=8",
            desc="mathvista_qwen25vl_mctsv8_vpw_rescoring_rollout8",
            log_name="mathvista_qwen25vl_mctsv8_vpw_rescoring_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root / "newoutput" / "mctsv8_vpw_rescoring" / "mathvista"
            ),
            require_empty_output_dir=True,
        )
    ]


def mathvision_vpw_rescoring_v2_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvision_vpw_rescoring_v2_rollout10",
            data_config="mathvision",
            prompt_method="mctsv8_vpw_rescoring_v2",
            input_override="prompt_method.mcts_rollouts=10",
            desc="mathvision_qwen25vl_mctsv8_vpw_rescoring_v2_rollout10",
            log_name=(
                "mathvision_qwen25vl_mctsv8_vpw_rescoring_v2_rollout10.log"
            ),
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_rescoring_v2"
                / "mathvision"
            ),
            require_empty_output_dir=True,
        )
    ]


def mathvista_vpw_rescoring_v2_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvista_vpw_rescoring_v2_rollout8",
            data_config="mathvista",
            prompt_method="mctsv8_vpw_rescoring_v2",
            input_override="prompt_method.mcts_rollouts=8",
            desc="mathvista_qwen25vl_mctsv8_vpw_rescoring_v2_rollout8",
            log_name=(
                "mathvista_qwen25vl_mctsv8_vpw_rescoring_v2_rollout8.log"
            ),
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_rescoring_v2"
                / "mathvista"
            ),
            require_empty_output_dir=True,
        )
    ]


def charxiv_baseline_then_vpw_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="charxiv_mctsv8_baseline_rollout8",
            data_config="charxiv",
            prompt_method="mctsv8",
            input_override="prompt_method.mcts_rollouts=8",
            desc="charxiv_qwen25vl_mctsv8_baseline_rollout8",
            log_name="charxiv_qwen25vl_mctsv8_baseline_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(project_root / "newoutput" / "baseline" / "charxiv"),
            require_empty_output_dir=True,
        ),
        Task(
            name="charxiv_mctsv8_vpw_rollout8",
            data_config="charxiv",
            prompt_method="mctsv8_vpw",
            input_override="prompt_method.mcts_rollouts=8",
            desc="charxiv_qwen25vl_mctsv8_vpw_rollout8",
            log_name="charxiv_qwen25vl_mctsv8_vpw_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(project_root / "newoutput" / "mctsv8_vpw" / "charxiv"),
            require_empty_output_dir=True,
        ),
    ]


def mathvision_rollout8_baseline_then_vpw_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvision_mctsv8_baseline_rollout8",
            data_config="mathvision",
            prompt_method="mctsv8",
            input_override="prompt_method.mcts_rollouts=8",
            desc="mathvision_qwen25vl_mctsv8_baseline_rollout8",
            log_name="mathvision_qwen25vl_mctsv8_baseline_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root / "newoutput" / "baseline_rollout8" / "mathvision"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvision_mctsv8_vpw_rollout8",
            data_config="mathvision",
            prompt_method="mctsv8_vpw",
            input_override="prompt_method.mcts_rollouts=8",
            desc="mathvision_qwen25vl_mctsv8_vpw_rollout8",
            log_name="mathvision_qwen25vl_mctsv8_vpw_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_rollout8"
                / "mathvision"
            ),
            require_empty_output_dir=True,
        ),
    ]


def mathvista_rollout6_baseline_then_vpw_tasks(project_root=PROJECT_ROOT):
    rollout_override = ("prompt_method.mcts_rollouts=6",)
    return [
        Task(
            name="mathvista_mctsv8_baseline_rollout6",
            data_config="mathvista",
            prompt_method="mctsv8",
            input_override="data.input_file=testmini.json",
            extra_overrides=rollout_override,
            desc="mathvista_qwen25vl_mctsv8_baseline_rollout6",
            log_name="mathvista_qwen25vl_mctsv8_baseline_rollout6.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root / "newoutput" / "baseline_rollout6" / "mathvista"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvista_mctsv8_vpw_rollout6",
            data_config="mathvista",
            prompt_method="mctsv8_vpw",
            input_override="data.input_file=testmini.json",
            extra_overrides=rollout_override,
            desc="mathvista_qwen25vl_mctsv8_vpw_rollout6",
            log_name="mathvista_qwen25vl_mctsv8_vpw_rollout6.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_rollout6"
                / "mathvista"
            ),
            require_empty_output_dir=True,
        ),
    ]


def unpruned_baseline_recovery_tasks(project_root=PROJECT_ROOT):
    rollout_eight = ("prompt_method.mcts_rollouts=8",)
    return [
        Task(
            name="mathvista_mctsv8a_unpruned_rollout6",
            data_config="mathvista",
            prompt_method="mctsv8_a",
            input_override="data.input_file=testmini.json",
            extra_overrides=("prompt_method.mcts_rollouts=6",),
            desc="mathvista_qwen25vl_mctsv8a_unpruned_rollout6",
            log_name="mathvista_qwen25vl_mctsv8a_unpruned_rollout6.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "baseline_unpruned_rollout6"
                / "mathvista"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="gsm8khard_mctsv8a_unpruned_rollout8_seed42_n300",
            data_config="math500",
            prompt_method="mctsv8_a",
            input_override=(
                "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/"
                "GSM8KHARD/test_seed42_n300.json"
            ),
            extra_overrides=rollout_eight,
            desc=(
                "gsm8khard_seed42_n300_qwen25_7b_"
                "mctsv8a_unpruned_rollout8"
            ),
            log_name=(
                "gsm8khard_seed42_n300_qwen25_7b_"
                "mctsv8a_unpruned_rollout8.log"
            ),
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "baseline_unpruned_rollout8"
                / "GSM8KHARD_seed42_n300"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvision_mctsv8a_unpruned_rollout8",
            data_config="mathvision",
            prompt_method="mctsv8_a",
            input_override="data.input_file=testmini.jsonl",
            extra_overrides=rollout_eight,
            desc="mathvision_qwen25vl_mctsv8a_unpruned_rollout8",
            log_name="mathvision_qwen25vl_mctsv8a_unpruned_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "baseline_unpruned_rollout8"
                / "mathvision"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="math500_mctsv8a_unpruned_rollout8",
            data_config="math500",
            prompt_method="mctsv8_a",
            input_override=(
                "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/"
                "MATH/test_all.json"
            ),
            extra_overrides=rollout_eight,
            desc="math500_qwen25_7b_mctsv8a_unpruned_rollout8",
            log_name="math500_qwen25_7b_mctsv8a_unpruned_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "baseline_unpruned_rollout8"
                / "math500"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="charxiv_mctsv8a_unpruned_rollout8",
            data_config="charxiv",
            prompt_method="mctsv8_a",
            input_override="data.split=val",
            extra_overrides=rollout_eight,
            desc="charxiv_qwen25vl_mctsv8a_unpruned_rollout8",
            log_name="charxiv_qwen25vl_mctsv8a_unpruned_rollout8.log",
            llm_config="qwen25vl_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "baseline_unpruned_rollout8"
                / "charxiv"
            ),
            require_empty_output_dir=True,
        ),
    ]


def math500_level4_v3_then_charxiv_tasks(project_root=PROJECT_ROOT):
    pending_charxiv = unpruned_baseline_recovery_tasks(project_root)[-1]
    return [
        Task(
            name="math500_level4_mctsv8_vpw_v3_rollout8",
            data_config="math500",
            prompt_method="mctsv8_vpw_v3",
            input_override=(
                f"data.input_file={project_root}/data/MATH/"
                "math500_level4.json"
            ),
            extra_overrides=("prompt_method.mcts_rollouts=8",),
            desc="math500_level4_qwen25_7b_mctsv8_vpw_v3_rollout8",
            log_name="math500_level4_qwen25_7b_mctsv8_vpw_v3_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_v3_rollout8"
                / "math500_level4"
            ),
            require_empty_output_dir=True,
        ),
        pending_charxiv,
    ]


def math500_level4_v4_groups_tasks(project_root=PROJECT_ROOT):
    base = project_root / "newoutput" / "mctsv8_vpw_v4_rollout8"
    dataset_root = project_root / "data" / "MATH"
    rollout = ("prompt_method.mcts_rollouts=8",)
    return [
        Task(name="math500_level4_v4_missing27", data_config="math500", prompt_method="mctsv8_vpw_v4", input_override=f"data.input_file={dataset_root}/math500_level4_missing27.json", extra_overrides=rollout, desc="math500_level4_missing27_qwen25_7b_mctsv8_vpw_v4_rollout8", log_name="math500_level4_missing27_qwen25_7b_mctsv8_vpw_v4_rollout8.log", llm_config="qwen25_7b", output_dir=str(base / "math500_level4_missing27"), require_empty_output_dir=True),
        Task(name="math500_level4_v4_present29", data_config="math500", prompt_method="mctsv8_vpw_v4", input_override=f"data.input_file={dataset_root}/math500_level4_present29.json", extra_overrides=rollout, desc="math500_level4_present29_qwen25_7b_mctsv8_vpw_v4_rollout8", log_name="math500_level4_present29_qwen25_7b_mctsv8_vpw_v4_rollout8.log", llm_config="qwen25_7b", output_dir=str(base / "math500_level4_present29"), require_empty_output_dir=True),
    ]


def math500_level4_v4_groups_then_charxiv_tasks(project_root=PROJECT_ROOT):
    pending_charxiv = unpruned_baseline_recovery_tasks(project_root)[-1]
    pending_charxiv = Task(**{**pending_charxiv.__dict__, "require_empty_output_dir": False})
    return math500_level4_v4_groups_tasks(project_root) + [pending_charxiv]


def math500_level4_v41_full_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="math500_level4_v41_full_rollout8",
            data_config="math500",
            prompt_method="mctsv8_vpw_v4_1",
            input_override=f"data.input_file={project_root}/data/MATH/math500_level4.json",
            extra_overrides=("prompt_method.mcts_rollouts=8",),
            desc="math500_level4_qwen25_7b_mctsv8_vpw_v4_1_rollout8",
            log_name="math500_level4_qwen25_7b_mctsv8_vpw_v4_1_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(project_root / "newoutput" / "mctsv8_vpw_v4_1_rollout8" / "math500_level4"),
            require_empty_output_dir=True,
        )
    ]


def math500_level4_present_then_v41_full_then_charxiv_tasks(project_root=PROJECT_ROOT):
    present29 = math500_level4_v4_groups_tasks(project_root)[1]
    v41_full = math500_level4_v41_full_tasks(project_root)[0]
    pending_charxiv = unpruned_baseline_recovery_tasks(project_root)[-1]
    pending_charxiv = Task(**{**pending_charxiv.__dict__, "require_empty_output_dir": False})
    return [present29, v41_full, pending_charxiv]


def mathvision_v41_then_charxiv_tasks(project_root=PROJECT_ROOT):
    pending_charxiv = unpruned_baseline_recovery_tasks(project_root)[-1]
    pending_charxiv = Task(**{**pending_charxiv.__dict__, "require_empty_output_dir": False})
    mathvision = Task(
        name="mathvision_mctsv8_vpw_v4_1_rollout8",
        data_config="mathvision",
        prompt_method="mctsv8_vpw_v4_1",
        input_override="data.input_file=testmini.jsonl",
        extra_overrides=("prompt_method.mcts_rollouts=8",),
        desc="mathvision_qwen25vl_mctsv8_vpw_v4_1_rollout8",
        log_name="mathvision_qwen25vl_mctsv8_vpw_v4_1_rollout8.log",
        llm_config="qwen25vl_7b",
        output_dir=str(project_root / "newoutput" / "mctsv8_vpw_v4_1_rollout8" / "mathvision"),
        require_empty_output_dir=True,
    )
    return [mathvision, pending_charxiv]


def gsm8khard_v41_correct50_incorrect50_then_mathvision_tasks(project_root=PROJECT_ROOT):
    dataset = project_root / "data" / "GSM8KHARD" / "test_seed42_n300_correct50_incorrect50.json"
    mathvision, pending_charxiv = mathvision_v41_then_charxiv_tasks(project_root)
    mathvision = Task(**{**mathvision.__dict__, "require_empty_output_dir": False})
    gsm = Task(
        name="gsm8khard_mctsv8_vpw_v4_1_correct50_incorrect50_rollout8",
        data_config="math500",
        prompt_method="mctsv8_vpw_v4_1",
        input_override=f"data.input_file={dataset}",
        extra_overrides=("prompt_method.mcts_rollouts=8",),
        desc="gsm8khard_seed42_n300_correct50_incorrect50_qwen25_7b_mctsv8_vpw_v4_1_rollout8",
        log_name="gsm8khard_seed42_n300_correct50_incorrect50_qwen25_7b_mctsv8_vpw_v4_1_rollout8.log",
        llm_config="qwen25_7b",
        output_dir=str(project_root / "newoutput" / "mctsv8_vpw_v4_1_rollout8" / "GSM8KHARD_seed42_n300_correct50_incorrect50"),
        require_empty_output_dir=True,
    )
    return [gsm, mathvision, pending_charxiv]


def mctsv8_vpw_v5_rollout2_tasks(project_root=PROJECT_ROOT):
    """Run the text-only Qwen2.5 v5 jobs after the active GPU1 queue."""
    model_path = "/home/jncsnlp4/SSD2/model/Qwen2.5-7b-Instruct"
    model_overrides = (
        "llm.name=Qwen2.5-7B-Instruct",
        f"llm.path={model_path}",
        "llm.text_only=true",
    )
    rollout = ("prompt_method.mcts_rollouts=2",)
    output_root = project_root / "newoutput" / "mctsv8_vpw_v5_rollout2"
    return [
        Task(
            name="aime2026_mctsv8_vpw_v5_rollout2",
            data_config="math500",
            prompt_method="mctsv8_vpw_v5",
            input_override=f"data.input_file={project_root}/data/AIME2026/test_all.json",
            extra_overrides=model_overrides + rollout,
            desc="aime2026_qwen25_7b_mctsv8_vpw_v5_rollout2",
            log_name="aime2026_qwen25_7b_mctsv8_vpw_v5_rollout2.log",
            llm_config="qwen25_7b",
            output_dir=str(output_root / "AIME2026"),
            require_empty_output_dir=True,
        ),
        Task(
            name="math500_level4_mctsv8_vpw_v5_rollout2",
            data_config="math500",
            prompt_method="mctsv8_vpw_v5",
            input_override=f"data.input_file={project_root}/data/MATH/math500_level4.json",
            extra_overrides=model_overrides + rollout,
            desc="math500_level4_qwen25_7b_mctsv8_vpw_v5_rollout2",
            log_name="math500_level4_qwen25_7b_mctsv8_vpw_v5_rollout2.log",
            llm_config="qwen25_7b",
            output_dir=str(output_root / "math500_level4"),
            require_empty_output_dir=True,
        ),
        Task(
            name="gsm8khard_100_mctsv8_vpw_v5_rollout2",
            data_config="math500",
            prompt_method="mctsv8_vpw_v5",
            input_override=(
                "data.input_file="
                f"{project_root}/data/GSM8KHARD/test_seed42_n300_correct50_incorrect50.json"
            ),
            extra_overrides=model_overrides + rollout,
            desc="gsm8khard_seed42_n300_correct50_incorrect50_qwen25_7b_mctsv8_vpw_v5_rollout2",
            log_name="gsm8khard_seed42_n300_correct50_incorrect50_qwen25_7b_mctsv8_vpw_v5_rollout2.log",
            llm_config="qwen25_7b",
            output_dir=str(output_root / "GSM8KHARD_seed42_n300_correct50_incorrect50"),
            require_empty_output_dir=True,
        ),
    ]


def aime2026_mctsv8_vpw_v5_5_rollout6_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="aime2026_mctsv8_vpw_v5_5_rollout6",
            data_config="math500",
            prompt_method="mctsv8_vpw_v5_5",
            input_override=(
                f"data.input_file={project_root}/data/AIME2026/test_all.json"
            ),
            extra_overrides=("prompt_method.mcts_rollouts=6",),
            desc="aime2026_qwen25_7b_mctsv8_vpw_v5_5_rollout6",
            log_name="aime2026_qwen25_7b_mctsv8_vpw_v5_5_rollout6.log",
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_v5_5_rollout6"
                / "AIME2026"
            ),
            require_empty_output_dir=True,
        )
    ]


def gsm8khard_mctsv8_vpw_v5_5_rollout6_tasks(project_root=PROJECT_ROOT):
    dataset = (
        "/home/jncsnlp4/SSD2/ZJJ/rStar/data/GSM8KHARD/"
        "test_seed42_n300.json"
    )
    return [
        Task(
            name="gsm8khard_mctsv8_vpw_v5_5_rollout6_seed42_n300",
            data_config="math500",
            prompt_method="mctsv8_vpw_v5_5",
            input_override=f"data.input_file={dataset}",
            extra_overrides=("prompt_method.mcts_rollouts=6",),
            desc=(
                "gsm8khard_seed42_n300_qwen25_7b_"
                "mctsv8_vpw_v5_5_rollout6"
            ),
            log_name=(
                "gsm8khard_seed42_n300_qwen25_7b_"
                "mctsv8_vpw_v5_5_rollout6.log"
            ),
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_v5_5_rollout6"
                / "GSM8KHARD_seed42_n300"
            ),
            require_empty_output_dir=True,
        )
    ]


def v55_qwen25vl_multimodal_smoke_tasks(project_root=PROJECT_ROOT):
    output_root = (
        project_root
        / "newoutput"
        / "mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke"
    )
    common_overrides = (
        "prompt_method.mcts_rollouts=6",
        "+data.max_samples=1",
    )
    return [
        Task(
            name="mathvision_mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke",
            data_config="mathvision",
            prompt_method="mctsv8_vpw_v5_5",
            input_override="data.input_file=testmini.jsonl",
            extra_overrides=common_overrides,
            desc="mathvision_qwen25vl_mctsv8_vpw_v5_5_rollout6_smoke",
            log_name=(
                "mathvision_qwen25vl_mctsv8_vpw_v5_5_"
                "rollout6_smoke.log"
            ),
            llm_config="qwen25vl_7b",
            output_dir=str(output_root / "mathvision"),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke",
            data_config="mathvista",
            prompt_method="mctsv8_vpw_v5_5",
            input_override="data.input_file=testmini.json",
            extra_overrides=common_overrides,
            desc="mathvista_qwen25vl_mctsv8_vpw_v5_5_rollout6_smoke",
            log_name=(
                "mathvista_qwen25vl_mctsv8_vpw_v5_5_"
                "rollout6_smoke.log"
            ),
            llm_config="qwen25vl_7b",
            output_dir=str(output_root / "mathvista"),
            require_empty_output_dir=True,
        ),
    ]


def v55_qwen25vl_multimodal_full_tasks(project_root=PROJECT_ROOT):
    output_root = (
        project_root / "newoutput" / "mctsv8_vpw_v5_5_qwen25vl_rollout6"
    )
    rollout = ("prompt_method.mcts_rollouts=6",)
    return [
        Task(
            name="mathvision_mctsv8_vpw_v5_5_qwen25vl_rollout6",
            data_config="mathvision",
            prompt_method="mctsv8_vpw_v5_5",
            input_override="data.input_file=testmini.jsonl",
            extra_overrides=rollout,
            desc="mathvision_qwen25vl_mctsv8_vpw_v5_5_rollout6",
            log_name="mathvision_qwen25vl_mctsv8_vpw_v5_5_rollout6.log",
            llm_config="qwen25vl_7b",
            output_dir=str(output_root / "mathvision"),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6",
            data_config="mathvista",
            prompt_method="mctsv8_vpw_v5_5",
            input_override="data.input_file=testmini.json",
            extra_overrides=rollout,
            desc="mathvista_qwen25vl_mctsv8_vpw_v5_5_rollout6",
            log_name="mathvista_qwen25vl_mctsv8_vpw_v5_5_rollout6.log",
            llm_config="qwen25vl_7b",
            output_dir=str(output_root / "mathvista"),
            require_empty_output_dir=True,
        ),
    ]


def gpu0_mctsv8a_mathvision_then_v55_mathvista_tasks(
    project_root=PROJECT_ROOT,
):
    mathvista = v55_qwen25vl_multimodal_full_tasks(project_root)[1]
    mathvision = Task(
        name="mathvision_mctsv8a_qwen25vl_rollout6",
        data_config="mathvision",
        prompt_method="mctsv8_a",
        input_override="data.input_file=testmini.jsonl",
        extra_overrides=("prompt_method.mcts_rollouts=6",),
        desc="mathvision_qwen25vl_mctsv8a_rollout6",
        log_name="mathvision_qwen25vl_mctsv8a_rollout6.log",
        llm_config="qwen25vl_7b",
        output_dir=str(
            project_root
            / "newoutput"
            / "mctsv8_a_qwen25vl_rollout6"
            / "mathvision"
        ),
        require_empty_output_dir=True,
    )
    return [mathvision, mathvista]


def aime2026_mctsv8a_rollout6_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="aime2026_mctsv8a_rollout6",
            data_config="math500",
            prompt_method="mctsv8_a",
            input_override=(
                f"data.input_file={project_root}/data/AIME2026/test_all.json"
            ),
            extra_overrides=("prompt_method.mcts_rollouts=6",),
            desc="aime2026_qwen25_7b_mctsv8a_rollout6",
            log_name="aime2026_qwen25_7b_mctsv8a_rollout6.log",
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_a_qwen25_rollout6"
                / "AIME2026"
            ),
            require_empty_output_dir=True,
        )
    ]


def gsm8khard_mctsv8a_rollout6_tasks(project_root=PROJECT_ROOT):
    dataset = (
        "/home/jncsnlp4/SSD2/ZJJ/rStar/data/GSM8KHARD/"
        "test_seed42_n300.json"
    )
    return [
        Task(
            name="gsm8khard_mctsv8a_rollout6_seed42_n300",
            data_config="math500",
            prompt_method="mctsv8_a",
            input_override=f"data.input_file={dataset}",
            extra_overrides=("prompt_method.mcts_rollouts=6",),
            desc="gsm8khard_seed42_n300_qwen25_7b_mctsv8a_rollout6",
            log_name=(
                "gsm8khard_seed42_n300_qwen25_7b_"
                "mctsv8a_rollout6.log"
            ),
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_a_qwen25_rollout6"
                / "GSM8KHARD_seed42_n300"
            ),
            require_empty_output_dir=True,
        )
    ]


def mctsv8_vpw_v5_rollout2_then_current_tasks(project_root=PROJECT_ROOT):
    """Put v5 first, then resume the interrupted current queue."""
    mathvision, pending_charxiv = mathvision_v41_then_charxiv_tasks(project_root)
    mathvision = Task(**{**mathvision.__dict__, "require_empty_output_dir": False})
    return mctsv8_vpw_v5_rollout2_tasks(project_root) + [mathvision, pending_charxiv]


def mctsv8_vpw_v5_codeassist_rollout2_tasks(project_root=PROJECT_ROOT):
    """Fresh AIME/Math500/GSM run after enabling A/B code execution."""
    output_root = project_root / "newoutput" / "mctsv8_vpw_v5_codeassist_rollout2"
    fresh = []
    for task in mctsv8_vpw_v5_rollout2_tasks(project_root):
        dataset_name = Path(task.output_dir).name
        fresh.append(
            Task(
                **{
                    **task.__dict__,
                    "name": task.name.replace("_mctsv8_vpw_v5_", "_codeassist_mctsv8_vpw_v5_"),
                    "desc": task.desc.replace("mctsv8_vpw_v5", "codeassist_mctsv8_vpw_v5"),
                    "log_name": task.log_name.replace("mctsv8_vpw_v5", "codeassist_mctsv8_vpw_v5"),
                    "output_dir": str(output_root / dataset_name),
                }
            )
        )
    return fresh


def aime2026_baseline_then_v41_then_mathvision_tasks(project_root=PROJECT_ROOT):
    dataset = project_root / "data" / "AIME2026" / "test_all.json"
    rollout_override = ("prompt_method.mcts_rollouts=8",)
    mathvision, pending_charxiv = mathvision_v41_then_charxiv_tasks(project_root)
    # Resume any partial MathVision output after the two AIME2026 jobs.
    mathvision = Task(**{**mathvision.__dict__, "require_empty_output_dir": False})
    return [
        Task(
            name="aime2026_mctsv8a_baseline_rollout8",
            data_config="math500",
            prompt_method="mctsv8_a",
            input_override=f"data.input_file={dataset}",
            extra_overrides=rollout_override,
            desc="aime2026_qwen25_7b_mctsv8a_baseline_rollout8",
            log_name="aime2026_qwen25_7b_mctsv8a_baseline_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(project_root / "newoutput" / "baseline_unpruned_rollout8" / "AIME2026"),
            require_empty_output_dir=True,
        ),
        Task(
            name="aime2026_mctsv8_vpw_v4_1_rollout8",
            data_config="math500",
            prompt_method="mctsv8_vpw_v4_1",
            input_override=f"data.input_file={dataset}",
            extra_overrides=rollout_override,
            desc="aime2026_qwen25_7b_mctsv8_vpw_v4_1_rollout8",
            log_name="aime2026_qwen25_7b_mctsv8_vpw_v4_1_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(project_root / "newoutput" / "mctsv8_vpw_v4_1_rollout8" / "AIME2026"),
            require_empty_output_dir=True,
        ),
        mathvision,
        pending_charxiv,
    ]


def aime2025_baseline_then_vpw_tasks(project_root=PROJECT_ROOT):
    dataset = "/home/jncsnlp4/SSD2/ZJJ/rStar/data/AIME2025/test_all.json"
    rollout_override = ("prompt_method.mcts_rollouts=8",)
    return [
        Task(
            name="aime2025_mctsv8_baseline_rollout8",
            data_config="math500",
            prompt_method="mctsv8",
            input_override=f"data.input_file={dataset}",
            extra_overrides=rollout_override,
            desc="aime2025_qwen25_7b_mctsv8_baseline_rollout8",
            log_name="aime2025_qwen25_7b_mctsv8_baseline_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(project_root / "newoutput" / "baseline" / "AIME2025"),
            require_empty_output_dir=True,
        ),
        Task(
            name="aime2025_mctsv8_vpw_rollout8",
            data_config="math500",
            prompt_method="mctsv8_vpw",
            input_override=f"data.input_file={dataset}",
            extra_overrides=rollout_override,
            desc="aime2025_qwen25_7b_mctsv8_vpw_rollout8",
            log_name="aime2025_qwen25_7b_mctsv8_vpw_rollout8.log",
            llm_config="qwen25_7b",
            output_dir=str(
                project_root / "newoutput" / "mctsv8_vpw" / "AIME2025"
            ),
            require_empty_output_dir=True,
        ),
    ]


def gsm8khard_rollout8_baseline_then_vpw_tasks(project_root=PROJECT_ROOT):
    dataset = (
        "/home/jncsnlp4/SSD2/ZJJ/rStar/data/GSM8KHARD/"
        "test_seed42_n300.json"
    )
    rollout_override = ("prompt_method.mcts_rollouts=8",)
    return [
        Task(
            name="gsm8khard_mctsv8_baseline_rollout8_seed42_n300",
            data_config="math500",
            prompt_method="mctsv8",
            input_override=f"data.input_file={dataset}",
            extra_overrides=rollout_override,
            desc="gsm8khard_seed42_n300_qwen25_7b_mctsv8_baseline_rollout8",
            log_name=(
                "gsm8khard_seed42_n300_qwen25_7b_mctsv8_baseline_rollout8.log"
            ),
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "baseline_rollout8"
                / "GSM8KHARD_seed42_n300"
            ),
            require_empty_output_dir=True,
        ),
        Task(
            name="gsm8khard_mctsv8_vpw_rollout8_seed42_n300",
            data_config="math500",
            prompt_method="mctsv8_vpw",
            input_override=f"data.input_file={dataset}",
            extra_overrides=rollout_override,
            desc="gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_rollout8",
            log_name=(
                "gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_rollout8.log"
            ),
            llm_config="qwen25_7b",
            output_dir=str(
                project_root
                / "newoutput"
                / "mctsv8_vpw_rollout8"
                / "GSM8KHARD_seed42_n300"
            ),
            require_empty_output_dir=True,
        ),
    ]


def math500_mctsv8_baseline_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="math500_mctsv8_baseline",
            data_config="math500",
            prompt_method="mctsv8",
            input_override="prompt_method.mcts_rollouts=8",
            desc="math500_qwen25_7b_mctsv8_baseline_rollout8",
            log_name="math500_qwen25_7b_mctsv8_baseline_rollout8.log",
            llm_config="qwen25_7b",
        )
    ]


def tot_experiment_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvision_tot",
            data_config="custom_mathvision",
            prompt_method="tot",
            input_override=(
                "data.run_file="
                f"{project_root}/data/Test/mathvision/"
                "generated_mathvision_qwen2_correct50_incorrect50.json"
            ),
            desc="mathvision_tot",
            log_name="mathvision_tot_qwen25vl_100.log",
            output_dir=str(project_root / "newoutput" / "ToT" / "mathvision"),
        ),
        Task(
            name="mathvista_tot",
            data_config="mathvista",
            prompt_method="tot",
            input_override=(
                "data.input_file="
                f"{project_root}/data/Test/mathvista/"
                "generated_mathvista_qwen2_correct100_incorrect100.json"
            ),
            desc="mathvista_tot",
            log_name="mathvista_tot_qwen25vl_200.log",
            output_dir=str(project_root / "newoutput" / "ToT" / "mathvista"),
        ),
    ]


def full_tot_experiment_tasks(project_root=PROJECT_ROOT):
    return [
        Task(
            name="mathvision_tot_full_304",
            data_config="mathvision",
            prompt_method="tot",
            input_override="data.input_file=testmini.jsonl",
            desc="mathvision_tot_full_304",
            log_name="mathvision_tot_qwen25vl_full_304.log",
            output_dir=str(project_root / "newoutput" / "ToT" / "mathvision"),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvista_tot_full_1000",
            data_config="mathvista",
            prompt_method="tot",
            input_override="data.input_file=testmini.json",
            desc="mathvista_tot_full_1000",
            log_name="mathvista_tot_qwen25vl_full_1000.log",
            output_dir=str(project_root / "newoutput" / "ToT" / "mathvista"),
            require_empty_output_dir=True,
        ),
    ]


def charxiv_baseline_then_vpw_then_full_tot_tasks(project_root=PROJECT_ROOT):
    return (
        charxiv_baseline_then_vpw_tasks(project_root)
        + full_tot_experiment_tasks(project_root)
    )


def supplemental_tot_and_cantor_tasks(project_root=PROJECT_ROOT):
    math500_input = "/home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json"
    return [
        Task(
            name="charxiv_tot_full_1000",
            data_config="charxiv",
            prompt_method="tot",
            input_override="data.split=val",
            desc="charxiv_qwen25vl_tot_full_1000",
            log_name="charxiv_tot_qwen25vl_full_1000.log",
            llm_config="qwen25vl_7b",
            output_dir=str(project_root / "newoutput" / "ToT" / "charxiv"),
            require_empty_output_dir=True,
        ),
        Task(
            name="math500_tot_full_500",
            data_config="math500",
            prompt_method="tot",
            input_override=f"data.input_file={math500_input}",
            desc="math500_qwen25_7b_tot_full_500",
            log_name="math500_tot_qwen25_7b_full_500.log",
            llm_config="qwen25_7b",
            output_dir=str(project_root / "newoutput" / "ToT" / "math500"),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvision_cantor_full_304",
            data_config="mathvision",
            prompt_method="cantor",
            input_override="data.input_file=testmini.jsonl",
            desc="mathvision_qwen25vl_cantor_full_304",
            log_name="mathvision_cantor_qwen25vl_full_304.log",
            llm_config="qwen25vl_7b",
            output_dir=str(project_root / "newoutput" / "cantor" / "mathvision"),
            require_empty_output_dir=True,
        ),
        Task(
            name="mathvista_cantor_full_1000",
            data_config="mathvista",
            prompt_method="cantor",
            input_override="data.input_file=testmini.json",
            desc="mathvista_qwen25vl_cantor_full_1000",
            log_name="mathvista_cantor_qwen25vl_full_1000.log",
            llm_config="qwen25vl_7b",
            output_dir=str(project_root / "newoutput" / "cantor" / "mathvista"),
            require_empty_output_dir=True,
        ),
        Task(
            name="charxiv_cantor_full_1000",
            data_config="charxiv",
            prompt_method="cantor",
            input_override="data.split=val",
            desc="charxiv_qwen25vl_cantor_full_1000",
            log_name="charxiv_cantor_qwen25vl_full_1000.log",
            llm_config="qwen25vl_7b",
            output_dir=str(project_root / "newoutput" / "cantor" / "charxiv"),
            require_empty_output_dir=True,
        ),
        Task(
            name="math500_cantor_full_500",
            data_config="math500",
            prompt_method="cantor",
            input_override=f"data.input_file={math500_input}",
            desc="math500_qwen25_7b_cantor_full_500",
            log_name="math500_cantor_qwen25_7b_full_500.log",
            llm_config="qwen25_7b",
            output_dir=str(project_root / "newoutput" / "cantor" / "math500"),
            require_empty_output_dir=True,
        ),
    ]


def gpu1_vpw_rescoring_v2_priority_then_cantor_tasks(
    project_root=PROJECT_ROOT,
):
    cantor_tasks = [
        task
        for task in supplemental_tot_and_cantor_tasks(project_root)
        if task.prompt_method == "cantor"
    ]
    return (
        mathvision_vpw_rescoring_v2_tasks(project_root)
        + mathvista_vpw_rescoring_v2_tasks(project_root)
        + cantor_tasks
    )


def math500_vpw_then_baseline_tasks(project_root=PROJECT_ROOT):
    return (
        math500_vpw_tasks(project_root)
        + math500_mctsv8_baseline_tasks(project_root)
        + tot_experiment_tasks(project_root)
    )


def math500_baseline_then_tot_tasks(project_root=PROJECT_ROOT):
    return (
        math500_mctsv8_baseline_tasks(project_root)
        + tot_experiment_tasks(project_root)
    )


def parse_gpu_states(output):
    states = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            raise ValueError(f"Unexpected nvidia-smi row: {line!r}")
        values = [int(field.split()[0]) for field in fields]
        states.append(GpuState(*values))
    return states


def idle_gpu_indices(
    states,
    reserved,
    max_memory_used_mb,
    max_utilization,
):
    return [
        state.index
        for state in states
        if state.index not in reserved
        and state.memory_used_mb <= max_memory_used_mb
        and state.utilization <= max_utilization
    ]


def build_inference_command(task, python_executable, project_root):
    command = [
        str(python_executable),
        "-u",
        str(project_root / "inference.py"),
        f"data={task.data_config}",
        f"llm={task.llm_config}",
        f"prompt_method={task.prompt_method}",
        task.input_override,
        *task.extra_overrides,
        f"desc={task.desc}",
    ]
    if task.output_dir is not None:
        command.append(f"hydra.run.dir={task.output_dir}")
    return command


def query_gpu_states(target_gpu_index=TARGET_GPU_INDEX):
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={target_gpu_index}",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_gpu_states(result.stdout)


def log(message):
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    print(f"[{timestamp}] {message}", flush=True)


def launch_task(task, gpu_index, run_logs_dir):
    if task.require_empty_output_dir and task.output_dir is not None:
        output_path = Path(task.output_dir)
        if output_path.exists() and (
            not output_path.is_dir() or any(output_path.iterdir())
        ):
            raise FileExistsError(
                f"refusing to launch {task.name}: output is not empty: "
                f"{output_path}"
            )
    command = build_inference_command(task, PYTHON_EXECUTABLE, PROJECT_ROOT)
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(gpu_index),
            "PYTHONPATH": str(PROJECT_ROOT),
            "TOKENIZERS_PARALLELISM": "true",
        }
    )
    run_logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_logs_dir / task.log_name
    log_handle = log_path.open("a", encoding="utf-8")
    log_handle.write(
        f"\n[{datetime.now().astimezone().isoformat()}] "
        f"launch GPU {gpu_index}: {' '.join(command)}\n"
    )
    log_handle.flush()
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env=environment,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log(
        f"started {task.name} on GPU {gpu_index}: "
        f"pid={process.pid}, log={log_path}"
    )
    return RunningTask(task, gpu_index, process, log_handle)


def run_queue(
    poll_seconds,
    max_memory_used_mb,
    max_utilization,
    tasks=None,
    target_gpu_index=TARGET_GPU_INDEX,
):
    pending = list(default_tasks() if tasks is None else tasks)
    running = {}
    failures = []
    run_logs_dir = PROJECT_ROOT / "run_logs"

    log(
        f"queue started with {len(pending)} tasks; scanning GPU "
        f"{target_gpu_index} only; idle means memory <= "
        f"{max_memory_used_mb} MiB and utilization <= {max_utilization}%"
    )
    while pending or running:
        for gpu_index, running_task in list(running.items()):
            return_code = running_task.process.poll()
            if return_code is None:
                continue
            running_task.log_handle.close()
            del running[gpu_index]
            if return_code == 0:
                log(f"completed {running_task.task.name} on GPU {gpu_index}")
            else:
                failures.append((running_task.task.name, return_code))
                log(
                    f"failed {running_task.task.name} on GPU {gpu_index}: "
                    f"exit={return_code}"
                )

        if pending:
            try:
                states = query_gpu_states(target_gpu_index)
            except (OSError, subprocess.CalledProcessError, ValueError) as error:
                log(f"GPU scan failed: {error}")
            else:
                available = idle_gpu_indices(
                    states,
                    reserved=set(running),
                    max_memory_used_mb=max_memory_used_mb,
                    max_utilization=max_utilization,
                )
                summary = ", ".join(
                    f"GPU {state.index}: {state.memory_used_mb} MiB, "
                    f"{state.utilization}%"
                    for state in states
                )
                log(f"scan: {summary}; available={available}")
                for gpu_index in available:
                    if not pending:
                        break
                    running[gpu_index] = launch_task(
                        pending.pop(0),
                        gpu_index,
                        run_logs_dir,
                    )

        if pending or running:
            time.sleep(poll_seconds)

    if failures:
        log(f"queue finished with failures: {failures}")
        return 1
    log("all queued tasks completed; scheduler stopping")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Run queued VReST jobs when a GPU becomes idle."
    )
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-memory-used-mb", type=int, default=1024)
    parser.add_argument("--max-utilization", type=int, default=10)
    parser.add_argument("--gpu-index", type=int, default=TARGET_GPU_INDEX)
    parser.add_argument(
        "--task-set",
        choices=(
            "default",
            "mathvista_prune_p3pro",
            "math500_vpw",
            "math500_vpw_smoke",
            "mathvision_vpw_rescoring",
            "mathvista_vpw_rescoring",
            "gpu1_vpw_rescoring_v2_priority_then_cantor",
            "charxiv_baseline_then_vpw",
            "mathvision_rollout8_baseline_then_vpw",
            "mathvista_rollout6_baseline_then_vpw",
            "unpruned_baseline_recovery",
            "math500_level4_v3_then_charxiv",
            "math500_level4_v4_groups",
            "math500_level4_v4_groups_then_charxiv",
            "math500_level4_present_then_v41_full_then_charxiv",
            "mathvision_v41_then_charxiv",
            "gsm8khard_v41_correct50_incorrect50_then_mathvision",
            "mctsv8_vpw_v5_rollout2",
            "mctsv8_vpw_v5_rollout2_then_current",
            "mctsv8_vpw_v5_codeassist_rollout2",
            "aime2026_mctsv8_vpw_v5_5_rollout6",
            "gsm8khard_mctsv8_vpw_v5_5_rollout6",
            "v55_qwen25vl_multimodal_smoke",
            "v55_qwen25vl_multimodal_full",
            "gpu0_mctsv8a_mathvision_then_v55_mathvista",
            "aime2026_mctsv8a_rollout6",
            "gsm8khard_mctsv8a_rollout6",
            "aime2026_baseline_then_v41_then_mathvision",
            "aime2025_baseline_then_vpw",
            "gsm8khard_rollout8_baseline_then_vpw",
            "charxiv_baseline_then_vpw_then_full_tot",
            "supplemental_tot_and_cantor",
            "tot_experiments",
            "math500_vpw_then_baseline",
            "math500_baseline_then_tot",
        ),
        action="append",
        default=None,
    )
    args = parser.parse_args()
    task_sets = {
        "default": default_tasks,
        "mathvista_prune_p3pro": mathvista_experiment_tasks,
        "math500_vpw": math500_vpw_tasks,
        "math500_vpw_smoke": math500_vpw_smoke_tasks,
        "mathvision_vpw_rescoring": mathvision_vpw_rescoring_tasks,
        "mathvista_vpw_rescoring": mathvista_vpw_rescoring_tasks,
        "gpu1_vpw_rescoring_v2_priority_then_cantor": (
            gpu1_vpw_rescoring_v2_priority_then_cantor_tasks
        ),
        "charxiv_baseline_then_vpw": charxiv_baseline_then_vpw_tasks,
        "mathvision_rollout8_baseline_then_vpw": (
            mathvision_rollout8_baseline_then_vpw_tasks
        ),
        "mathvista_rollout6_baseline_then_vpw": (
            mathvista_rollout6_baseline_then_vpw_tasks
        ),
        "unpruned_baseline_recovery": unpruned_baseline_recovery_tasks,
        "math500_level4_v3_then_charxiv": (
            math500_level4_v3_then_charxiv_tasks
        ),
        "math500_level4_v4_groups": math500_level4_v4_groups_tasks,
        "math500_level4_v4_groups_then_charxiv": math500_level4_v4_groups_then_charxiv_tasks,
        "math500_level4_present_then_v41_full_then_charxiv": math500_level4_present_then_v41_full_then_charxiv_tasks,
        "mathvision_v41_then_charxiv": mathvision_v41_then_charxiv_tasks,
        "gsm8khard_v41_correct50_incorrect50_then_mathvision": (
            gsm8khard_v41_correct50_incorrect50_then_mathvision_tasks
        ),
        "mctsv8_vpw_v5_rollout2": mctsv8_vpw_v5_rollout2_tasks,
        "mctsv8_vpw_v5_rollout2_then_current": mctsv8_vpw_v5_rollout2_then_current_tasks,
        "mctsv8_vpw_v5_codeassist_rollout2": mctsv8_vpw_v5_codeassist_rollout2_tasks,
        "aime2026_mctsv8_vpw_v5_5_rollout6": (
            aime2026_mctsv8_vpw_v5_5_rollout6_tasks
        ),
        "gsm8khard_mctsv8_vpw_v5_5_rollout6": (
            gsm8khard_mctsv8_vpw_v5_5_rollout6_tasks
        ),
        "v55_qwen25vl_multimodal_smoke": (
            v55_qwen25vl_multimodal_smoke_tasks
        ),
        "v55_qwen25vl_multimodal_full": (
            v55_qwen25vl_multimodal_full_tasks
        ),
        "gpu0_mctsv8a_mathvision_then_v55_mathvista": (
            gpu0_mctsv8a_mathvision_then_v55_mathvista_tasks
        ),
        "aime2026_mctsv8a_rollout6": aime2026_mctsv8a_rollout6_tasks,
        "gsm8khard_mctsv8a_rollout6": (
            gsm8khard_mctsv8a_rollout6_tasks
        ),
        "aime2026_baseline_then_v41_then_mathvision": aime2026_baseline_then_v41_then_mathvision_tasks,
        "aime2025_baseline_then_vpw": aime2025_baseline_then_vpw_tasks,
        "gsm8khard_rollout8_baseline_then_vpw": (
            gsm8khard_rollout8_baseline_then_vpw_tasks
        ),
        "charxiv_baseline_then_vpw_then_full_tot": (
            charxiv_baseline_then_vpw_then_full_tot_tasks
        ),
        "supplemental_tot_and_cantor": supplemental_tot_and_cantor_tasks,
        "tot_experiments": tot_experiment_tasks,
        "math500_vpw_then_baseline": math500_vpw_then_baseline_tasks,
        "math500_baseline_then_tot": math500_baseline_then_tot_tasks,
    }
    selected_task_sets = args.task_set or ["default"]
    tasks = [
        task
        for task_set_name in selected_task_sets
        for task in task_sets[task_set_name]()
    ]
    raise SystemExit(
        run_queue(
            poll_seconds=args.poll_seconds,
            max_memory_used_mb=args.max_memory_used_mb,
            max_utilization=args.max_utilization,
            tasks=tasks,
            target_gpu_index=args.gpu_index,
        )
    )


if __name__ == "__main__":
    main()
