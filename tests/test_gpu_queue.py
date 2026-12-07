from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

from omegaconf import OmegaConf

import scripts.gpu_queue as gpu_queue
from scripts.gpu_queue import (
    GpuState,
    RunningTask,
    Task,
    build_inference_command,
    idle_gpu_indices,
    parse_gpu_states,
)


def test_parse_gpu_states_reads_nvidia_smi_csv():
    states = parse_gpu_states("0, 512, 2\n1, 6047, 100\n")

    assert [(state.index, state.memory_used_mb, state.utilization) for state in states] == [
        (0, 512, 2),
        (1, 6047, 100),
    ]


def test_idle_gpu_indices_excludes_busy_and_reserved_gpus():
    states = parse_gpu_states("0, 512, 2\n1, 128, 0\n2, 6047, 100\n")

    assert idle_gpu_indices(
        states,
        reserved={1},
        max_memory_used_mb=1024,
        max_utilization=10,
    ) == [0]


def test_query_gpu_states_only_scans_gpu_zero(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return SimpleNamespace(stdout="0, 512, 2\n")

    monkeypatch.setattr(gpu_queue.subprocess, "run", fake_run)

    states = gpu_queue.query_gpu_states()

    assert captured["command"] == [
        "nvidia-smi",
        "--id=0",
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    assert [state.index for state in states] == [0]


def test_query_gpu_states_scans_requested_gpu_one(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return SimpleNamespace(stdout="1, 2, 0\n")

    monkeypatch.setattr(gpu_queue.subprocess, "run", fake_run)

    states = gpu_queue.query_gpu_states(target_gpu_index=1)

    assert captured["command"][1] == "--id=1"
    assert [state.index for state in states] == [1]


def test_build_mathvision_command_uses_custom_subset_file():
    task = Task(
        name="mathvision",
        data_config="custom_mathvision",
        prompt_method="mctsv8_a",
        input_override="data.run_file=/datasets/mathvision.json",
        desc="mathvision_subset",
        log_name="mathvision.log",
    )

    command = build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )

    assert command == [
        "/env/bin/python",
        "-u",
        "/repo/inference.py",
        "data=custom_mathvision",
        "llm=qwen25vl_7b",
        "prompt_method=mctsv8_a",
        "data.run_file=/datasets/mathvision.json",
        "desc=mathvision_subset",
    ]


def test_build_charxiv_command_uses_custom_input_file():
    task = Task(
        name="charxiv",
        data_config="custom_charxiv",
        prompt_method="mctsv8_a",
        input_override="data.input_file=/datasets/charxiv.json",
        desc="charxiv_subset",
        log_name="charxiv.log",
    )

    command = build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )

    assert command[3:] == [
        "data=custom_charxiv",
        "llm=qwen25vl_7b",
        "prompt_method=mctsv8_a",
        "data.input_file=/datasets/charxiv.json",
        "desc=charxiv_subset",
    ]


def test_mathvista_experiment_tasks_run_pruning_then_pruning_with_p3pro():
    tasks = gpu_queue.mathvista_experiment_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.prompt_method,
            task.input_override,
            task.desc,
        )
        for task in tasks
    ] == [
        (
            "mathvista_prune_t08",
            "mathvista",
            "mctsv8_b",
            "data.input_file=/repo/data/Test/mathvista/"
            "generated_mathvista_qwen2_correct100_incorrect100.json",
            "mathvista_qwen2_correct100_incorrect100_prune_t08",
        ),
        (
            "mathvista_prune_p3pro_t08",
            "mathvista",
            "mctsv8_c",
            "data.input_file=/repo/data/Test/mathvista/"
            "generated_mathvista_qwen2_correct100_incorrect100.json",
            "mathvista_qwen2_correct100_incorrect100_prune_p3pro_t08",
        ),
    ]


def test_math500_vpw_task_builds_requested_text_model_command():
    tasks = gpu_queue.math500_vpw_tasks(Path("/repo"))

    assert len(tasks) == 1
    task = tasks[0]
    assert (
        task.name,
        task.data_config,
        task.llm_config,
        task.prompt_method,
        task.input_override,
        task.desc,
        task.log_name,
    ) == (
        "math500_vpw",
        "math500",
        "qwen25_7b",
        "mctsv8_vpw",
        "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json",
        "math500_qwen25_7b_vpw_rollout8",
        "math500_qwen25_7b_mctsv8_vpw_rollout8.log",
    )
    assert build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    ) == [
        "/env/bin/python",
        "-u",
        "/repo/inference.py",
        "data=math500",
        "llm=qwen25_7b",
        "prompt_method=mctsv8_vpw",
        "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json",
        "desc=math500_qwen25_7b_vpw_rollout8",
    ]


def test_math500_vpw_smoke_task_limits_run_to_one_record():
    task = gpu_queue.math500_vpw_smoke_tasks(Path("/repo"))[0]

    assert task.input_override == "data.max_samples=1"
    assert task.desc == "math500_qwen25_7b_vpw_rollout8_smoke"
    assert build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )[3:] == [
        "data=math500",
        "llm=qwen25_7b",
        "prompt_method=mctsv8_vpw",
        "data.max_samples=1",
        "desc=math500_qwen25_7b_vpw_rollout8_smoke",
    ]


def test_math500_mctsv8_baseline_uses_rollout_eight_and_distinct_output():
    task = gpu_queue.math500_mctsv8_baseline_tasks(Path("/repo"))[0]

    assert (
        task.name,
        task.data_config,
        task.llm_config,
        task.prompt_method,
        task.input_override,
        task.desc,
        task.log_name,
    ) == (
        "math500_mctsv8_baseline",
        "math500",
        "qwen25_7b",
        "mctsv8",
        "prompt_method.mcts_rollouts=8",
        "math500_qwen25_7b_mctsv8_baseline_rollout8",
        "math500_qwen25_7b_mctsv8_baseline_rollout8.log",
    )
    assert build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )[3:] == [
        "data=math500",
        "llm=qwen25_7b",
        "prompt_method=mctsv8",
        "prompt_method.mcts_rollouts=8",
        "desc=math500_qwen25_7b_mctsv8_baseline_rollout8",
    ]


def test_mathvision_vpw_rescoring_uses_qwen25vl_rollout_ten():
    task = gpu_queue.mathvision_vpw_rescoring_tasks(Path("/repo"))[0]

    assert (
        task.name,
        task.data_config,
        task.llm_config,
        task.prompt_method,
        task.input_override,
        task.desc,
        task.log_name,
        task.output_dir,
    ) == (
        "mathvision_vpw_rescoring_rollout10",
        "mathvision",
        "qwen25vl_7b",
        "mctsv8_vpw_rescoring",
        "prompt_method.mcts_rollouts=10",
        "mathvision_qwen25vl_mctsv8_vpw_rescoring_rollout10",
        "mathvision_qwen25vl_mctsv8_vpw_rescoring_rollout10.log",
        "/repo/newoutput/mctsv8_vpw_rescoring/mathvision",
    )
    assert build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )[3:] == [
        "data=mathvision",
        "llm=qwen25vl_7b",
        "prompt_method=mctsv8_vpw_rescoring",
        "prompt_method.mcts_rollouts=10",
        "desc=mathvision_qwen25vl_mctsv8_vpw_rescoring_rollout10",
        "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rescoring/mathvision",
    ]


def test_mathvista_vpw_rescoring_uses_qwen25vl_rollout_eight_and_protected_output():
    task = gpu_queue.mathvista_vpw_rescoring_tasks(Path("/repo"))[0]

    assert (
        task.name,
        task.data_config,
        task.llm_config,
        task.prompt_method,
        task.input_override,
        task.desc,
        task.log_name,
        task.output_dir,
        task.require_empty_output_dir,
    ) == (
        "mathvista_vpw_rescoring_rollout8",
        "mathvista",
        "qwen25vl_7b",
        "mctsv8_vpw_rescoring",
        "prompt_method.mcts_rollouts=8",
        "mathvista_qwen25vl_mctsv8_vpw_rescoring_rollout8",
        "mathvista_qwen25vl_mctsv8_vpw_rescoring_rollout8.log",
        "/repo/newoutput/mctsv8_vpw_rescoring/mathvista",
        True,
    )
    assert build_inference_command(
        task,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )[3:] == [
        "data=mathvista",
        "llm=qwen25vl_7b",
        "prompt_method=mctsv8_vpw_rescoring",
        "prompt_method.mcts_rollouts=8",
        "desc=mathvista_qwen25vl_mctsv8_vpw_rescoring_rollout8",
        "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rescoring/mathvista",
    ]


def test_charxiv_baseline_then_vpw_tasks_use_rollout_eight_and_exact_outputs():
    tasks = gpu_queue.charxiv_baseline_then_vpw_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.output_dir,
        )
        for task in tasks
    ] == [
        (
            "charxiv_mctsv8_baseline_rollout8",
            "charxiv",
            "qwen25vl_7b",
            "mctsv8",
            "prompt_method.mcts_rollouts=8",
            "/repo/newoutput/baseline/charxiv",
        ),
        (
            "charxiv_mctsv8_vpw_rollout8",
            "charxiv",
            "qwen25vl_7b",
            "mctsv8_vpw",
            "prompt_method.mcts_rollouts=8",
            "/repo/newoutput/mctsv8_vpw/charxiv",
        ),
    ]
    assert all(task.require_empty_output_dir for task in tasks)
    assert [
        build_inference_command(
            task,
            python_executable=Path("/env/bin/python"),
            project_root=Path("/repo"),
        )[3:]
        for task in tasks
    ] == [
        [
            "data=charxiv",
            "llm=qwen25vl_7b",
            "prompt_method=mctsv8",
            "prompt_method.mcts_rollouts=8",
            "desc=charxiv_qwen25vl_mctsv8_baseline_rollout8",
            "hydra.run.dir=/repo/newoutput/baseline/charxiv",
        ],
        [
            "data=charxiv",
            "llm=qwen25vl_7b",
            "prompt_method=mctsv8_vpw",
            "prompt_method.mcts_rollouts=8",
            "desc=charxiv_qwen25vl_mctsv8_vpw_rollout8",
            "hydra.run.dir=/repo/newoutput/mctsv8_vpw/charxiv",
        ],
    ]


def test_mathvision_rollout8_baseline_then_vpw_tasks_are_comparable_and_protected():
    tasks = gpu_queue.mathvision_rollout8_baseline_then_vpw_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "mathvision_mctsv8_baseline_rollout8",
            "mathvision",
            "qwen25vl_7b",
            "mctsv8",
            "prompt_method.mcts_rollouts=8",
            "mathvision_qwen25vl_mctsv8_baseline_rollout8",
            "mathvision_qwen25vl_mctsv8_baseline_rollout8.log",
            "/repo/newoutput/baseline_rollout8/mathvision",
            True,
        ),
        (
            "mathvision_mctsv8_vpw_rollout8",
            "mathvision",
            "qwen25vl_7b",
            "mctsv8_vpw",
            "prompt_method.mcts_rollouts=8",
            "mathvision_qwen25vl_mctsv8_vpw_rollout8",
            "mathvision_qwen25vl_mctsv8_vpw_rollout8.log",
            "/repo/newoutput/mctsv8_vpw_rollout8/mathvision",
            True,
        ),
    ]
    assert [
        build_inference_command(
            task,
            python_executable=Path("/env/bin/python"),
            project_root=Path("/repo"),
        )[3:]
        for task in tasks
    ] == [
        [
            "data=mathvision",
            "llm=qwen25vl_7b",
            "prompt_method=mctsv8",
            "prompt_method.mcts_rollouts=8",
            "desc=mathvision_qwen25vl_mctsv8_baseline_rollout8",
            "hydra.run.dir=/repo/newoutput/baseline_rollout8/mathvision",
        ],
        [
            "data=mathvision",
            "llm=qwen25vl_7b",
            "prompt_method=mctsv8_vpw",
            "prompt_method.mcts_rollouts=8",
            "desc=mathvision_qwen25vl_mctsv8_vpw_rollout8",
            "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rollout8/mathvision",
        ],
    ]


def test_launch_task_rejects_nonempty_protected_output_directory(
    monkeypatch, tmp_path
):
    output_dir = tmp_path / "charxiv"
    output_dir.mkdir()
    (output_dir / "generation.json").write_text("{}", encoding="utf-8")
    task = Task(
        name="charxiv_baseline",
        data_config="charxiv",
        prompt_method="mctsv8",
        input_override="prompt_method.mcts_rollouts=8",
        desc="charxiv_baseline",
        log_name="charxiv_baseline.log",
        output_dir=str(output_dir),
        require_empty_output_dir=True,
    )
    monkeypatch.setattr(
        gpu_queue.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("protected task must not launch")
        ),
    )

    try:
        gpu_queue.launch_task(task, 1, tmp_path / "logs")
    except FileExistsError as error:
        assert str(output_dir) in str(error)
    else:
        raise AssertionError("expected protected output directory rejection")


def test_math500_combined_queue_orders_vpw_before_baseline():
    tasks = gpu_queue.math500_vpw_then_baseline_tasks(Path("/repo"))

    assert [task.name for task in tasks] == [
        "math500_vpw",
        "math500_mctsv8_baseline",
        "mathvision_tot",
        "mathvista_tot",
    ]


def test_tot_tasks_use_requested_datasets_and_exact_output_directories():
    tasks = gpu_queue.tot_experiment_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.prompt_method,
            task.input_override,
            task.output_dir,
        )
        for task in tasks
    ] == [
        (
            "mathvision_tot",
            "custom_mathvision",
            "tot",
            "data.run_file=/repo/data/Test/mathvision/"
            "generated_mathvision_qwen2_correct50_incorrect50.json",
            "/repo/newoutput/ToT/mathvision",
        ),
        (
            "mathvista_tot",
            "mathvista",
            "tot",
            "data.input_file=/repo/data/Test/mathvista/"
            "generated_mathvista_qwen2_correct100_incorrect100.json",
            "/repo/newoutput/ToT/mathvista",
        ),
    ]

    mathvision_command = build_inference_command(
        tasks[0],
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )
    assert "prompt_method=tot" in mathvision_command
    assert "hydra.run.dir=/repo/newoutput/ToT/mathvision" in mathvision_command
    assert not any("rollout" in argument for argument in mathvision_command)


def test_baseline_handoff_queue_runs_tot_tasks_after_baseline():
    tasks = gpu_queue.math500_baseline_then_tot_tasks(Path("/repo"))

    assert [task.name for task in tasks] == [
        "math500_mctsv8_baseline",
        "mathvision_tot",
        "mathvista_tot",
    ]


def test_mathvista_experiment_configs_use_point_eight_thresholds():
    config_dir = Path(__file__).parents[1] / "configs" / "prompt_method"
    prune = OmegaConf.load(config_dir / "mctsv8_b.yaml")
    prune_p3pro = OmegaConf.load(config_dir / "mctsv8_c.yaml")

    assert prune.prune_low_reward_nodes is True
    assert prune.use_p3pro_for_low_answer is False
    assert prune.prune_reward_threshold == 0.8

    assert prune_p3pro.prune_low_reward_nodes is True
    assert prune_p3pro.use_p3pro_for_low_answer is True
    assert prune_p3pro.prune_reward_threshold == 0.8
    assert prune_p3pro.p3pro_question_threshold == 0.8
    assert prune_p3pro.p3pro_answer_threshold == 0.8


def test_run_queue_stops_after_all_tasks_complete(monkeypatch, capsys):
    task = Task(
        name="mathvision",
        data_config="custom_mathvision",
        prompt_method="mctsv8_a",
        input_override="data.run_file=/datasets/mathvision.json",
        desc="mathvision_subset",
        log_name="mathvision.log",
    )

    class CompletedProcess:
        def poll(self):
            return 0

    class LogHandle:
        closed = False

        def close(self):
            self.closed = True

    log_handle = LogHandle()

    monkeypatch.setattr(gpu_queue, "default_tasks", lambda: [task])
    monkeypatch.setattr(
        gpu_queue,
        "query_gpu_states",
        lambda target_gpu_index=0: [
            GpuState(index=target_gpu_index, memory_used_mb=0, utilization=0)
        ],
    )
    monkeypatch.setattr(
        gpu_queue,
        "launch_task",
        lambda queued_task, gpu_index, run_logs_dir: RunningTask(
            queued_task,
            gpu_index,
            CompletedProcess(),
            log_handle,
        ),
    )
    monkeypatch.setattr(gpu_queue.time, "sleep", lambda _: None)

    assert gpu_queue.run_queue(30, 1024, 10) == 0
    assert log_handle.closed
    assert "all queued tasks completed; scheduler stopping" in capsys.readouterr().out


def test_run_queue_queries_and_launches_only_explicit_gpu_one(monkeypatch):
    task = Task(
        name="math500_vpw",
        data_config="math500",
        prompt_method="mctsv8_vpw",
        input_override="data.input_file=/datasets/math500.json",
        desc="math500_vpw",
        log_name="math500_vpw.log",
        llm_config="qwen25_7b",
    )
    observed = {"queries": [], "launches": []}

    class CompletedProcess:
        def poll(self):
            return 0

    class LogHandle:
        def close(self):
            return None

    def fake_query(target_gpu_index=0):
        observed["queries"].append(target_gpu_index)
        return [GpuState(index=target_gpu_index, memory_used_mb=0, utilization=0)]

    def fake_launch(queued_task, gpu_index, run_logs_dir):
        observed["launches"].append((queued_task.name, gpu_index))
        return RunningTask(queued_task, gpu_index, CompletedProcess(), LogHandle())

    monkeypatch.setattr(gpu_queue, "query_gpu_states", fake_query)
    monkeypatch.setattr(gpu_queue, "launch_task", fake_launch)
    monkeypatch.setattr(gpu_queue.time, "sleep", lambda _: None)

    assert gpu_queue.run_queue(
        30,
        1024,
        10,
        tasks=[task],
        target_gpu_index=1,
    ) == 0
    assert observed == {
        "queries": [1],
        "launches": [("math500_vpw", 1)],
    }


def test_launch_task_uses_pci_order_numeric_index_for_vllm(monkeypatch, tmp_path):
    task = Task(
        name="math500_vpw",
        data_config="math500",
        prompt_method="mctsv8_vpw",
        input_override="data.input_file=/datasets/math500.json",
        desc="math500_vpw",
        log_name="math500_vpw.log",
        llm_config="qwen25_7b",
    )
    captured = {}

    class FakeProcess:
        pid = 12345

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return FakeProcess()

    monkeypatch.setattr(gpu_queue.subprocess, "Popen", fake_popen)

    running = gpu_queue.launch_task(task, 1, tmp_path)
    running.log_handle.close()

    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert captured["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_main_passes_gpu_one_and_combined_task_set_to_queue(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "math500_vpw_then_baseline",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "math500_vpw",
        "math500_mctsv8_baseline",
        "mathvision_tot",
        "mathvista_tot",
    ]


def test_main_accepts_baseline_then_tot_handoff_task_set(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "math500_baseline_then_tot",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert [task.name for task in captured["tasks"]] == [
        "math500_mctsv8_baseline",
        "mathvision_tot",
        "mathvista_tot",
    ]


def test_main_accepts_tot_experiments_task_set(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "tot_experiments",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvision_tot",
        "mathvista_tot",
    ]


def test_main_passes_gpu_one_and_mathvision_vpw_rescoring_task(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "mathvision_vpw_rescoring",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvision_vpw_rescoring_rollout10"
    ]


def test_main_accepts_mathvista_vpw_rescoring_task_set(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "mathvista_vpw_rescoring",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvista_vpw_rescoring_rollout8"
    ]


def test_main_passes_gpu_one_and_charxiv_baseline_then_vpw_tasks(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "charxiv_baseline_then_vpw",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "charxiv_mctsv8_baseline_rollout8",
        "charxiv_mctsv8_vpw_rollout8",
    ]


def test_main_accepts_mathvision_rollout8_baseline_then_vpw_on_gpu_one(
    monkeypatch,
):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "mathvision_rollout8_baseline_then_vpw",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvision_mctsv8_baseline_rollout8",
        "mathvision_mctsv8_vpw_rollout8",
    ]


def test_full_tot_tasks_use_complete_datasets_and_protected_output_directories():
    tasks = gpu_queue.full_tot_experiment_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.prompt_method,
            task.input_override,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "mathvision_tot_full_304",
            "mathvision",
            "tot",
            "data.input_file=testmini.jsonl",
            "/repo/newoutput/ToT/mathvision",
            True,
        ),
        (
            "mathvista_tot_full_1000",
            "mathvista",
            "tot",
            "data.input_file=testmini.json",
            "/repo/newoutput/ToT/mathvista",
            True,
        ),
    ]


def test_charxiv_then_full_tot_queue_preserves_requested_order():
    tasks = gpu_queue.charxiv_baseline_then_vpw_then_full_tot_tasks(Path("/repo"))

    assert [task.name for task in tasks] == [
        "charxiv_mctsv8_baseline_rollout8",
        "charxiv_mctsv8_vpw_rollout8",
        "mathvision_tot_full_304",
        "mathvista_tot_full_1000",
    ]


def test_main_accepts_charxiv_then_full_tot_task_set(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "charxiv_baseline_then_vpw_then_full_tot",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "charxiv_mctsv8_baseline_rollout8",
        "charxiv_mctsv8_vpw_rollout8",
        "mathvision_tot_full_304",
        "mathvista_tot_full_1000",
    ]


def test_supplemental_tot_and_cantor_tasks_use_real_models_and_exact_outputs():
    tasks = gpu_queue.supplemental_tot_and_cantor_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "charxiv_tot_full_1000",
            "charxiv",
            "qwen25vl_7b",
            "tot",
            "data.split=val",
            "/repo/newoutput/ToT/charxiv",
            True,
        ),
        (
            "math500_tot_full_500",
            "math500",
            "qwen25_7b",
            "tot",
            "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json",
            "/repo/newoutput/ToT/math500",
            True,
        ),
        (
            "mathvision_cantor_full_304",
            "mathvision",
            "qwen25vl_7b",
            "cantor",
            "data.input_file=testmini.jsonl",
            "/repo/newoutput/cantor/mathvision",
            True,
        ),
        (
            "mathvista_cantor_full_1000",
            "mathvista",
            "qwen25vl_7b",
            "cantor",
            "data.input_file=testmini.json",
            "/repo/newoutput/cantor/mathvista",
            True,
        ),
        (
            "charxiv_cantor_full_1000",
            "charxiv",
            "qwen25vl_7b",
            "cantor",
            "data.split=val",
            "/repo/newoutput/cantor/charxiv",
            True,
        ),
        (
            "math500_cantor_full_500",
            "math500",
            "qwen25_7b",
            "cantor",
            "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/MATH/test_all.json",
            "/repo/newoutput/cantor/math500",
            True,
        ),
    ]


def test_cantor_config_supplies_runtime_fields():
    config_dir = Path(__file__).parents[1] / "configs" / "prompt_method"
    cantor = OmegaConf.load(config_dir / "cantor.yaml")

    assert cantor.name == "cantor"
    assert cantor.file_introduction == "capability-routed Cantor reasoning"
    assert cantor.is_rephrasing_question is False
    assert cantor.data_id == -1
    assert cantor.attempt_num == 3
    assert cantor.is_kv_cache is True


def test_main_accepts_supplemental_tot_and_cantor_task_set(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "supplemental_tot_and_cantor",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "charxiv_tot_full_1000",
        "math500_tot_full_500",
        "mathvision_cantor_full_304",
        "mathvista_cantor_full_1000",
        "charxiv_cantor_full_1000",
        "math500_cantor_full_500",
    ]


def test_vpw_rescoring_v2_tasks_use_exact_rollouts_and_protected_outputs():
    mathvision = gpu_queue.mathvision_vpw_rescoring_v2_tasks(Path("/repo"))[0]
    mathvista = gpu_queue.mathvista_vpw_rescoring_v2_tasks(Path("/repo"))[0]

    assert (
        mathvision.name,
        mathvision.data_config,
        mathvision.llm_config,
        mathvision.prompt_method,
        mathvision.input_override,
        mathvision.output_dir,
        mathvision.require_empty_output_dir,
    ) == (
        "mathvision_vpw_rescoring_v2_rollout10",
        "mathvision",
        "qwen25vl_7b",
        "mctsv8_vpw_rescoring_v2",
        "prompt_method.mcts_rollouts=10",
        "/repo/newoutput/mctsv8_vpw_rescoring_v2/mathvision",
        True,
    )
    assert (
        mathvista.name,
        mathvista.data_config,
        mathvista.llm_config,
        mathvista.prompt_method,
        mathvista.input_override,
        mathvista.output_dir,
        mathvista.require_empty_output_dir,
    ) == (
        "mathvista_vpw_rescoring_v2_rollout8",
        "mathvista",
        "qwen25vl_7b",
        "mctsv8_vpw_rescoring_v2",
        "prompt_method.mcts_rollouts=8",
        "/repo/newoutput/mctsv8_vpw_rescoring_v2/mathvista",
        True,
    )
    assert build_inference_command(
        mathvision,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )[3:] == [
        "data=mathvision",
        "llm=qwen25vl_7b",
        "prompt_method=mctsv8_vpw_rescoring_v2",
        "prompt_method.mcts_rollouts=10",
        "desc=mathvision_qwen25vl_mctsv8_vpw_rescoring_v2_rollout10",
        "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rescoring_v2/mathvision",
    ]
    assert build_inference_command(
        mathvista,
        python_executable=Path("/env/bin/python"),
        project_root=Path("/repo"),
    )[3:] == [
        "data=mathvista",
        "llm=qwen25vl_7b",
        "prompt_method=mctsv8_vpw_rescoring_v2",
        "prompt_method.mcts_rollouts=8",
        "desc=mathvista_qwen25vl_mctsv8_vpw_rescoring_v2_rollout8",
        "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rescoring_v2/mathvista",
    ]


def test_gpu1_v2_priority_queue_runs_v2_before_existing_cantor_tasks():
    tasks = gpu_queue.gpu1_vpw_rescoring_v2_priority_then_cantor_tasks(
        Path("/repo")
    )

    assert [task.name for task in tasks] == [
        "mathvision_vpw_rescoring_v2_rollout10",
        "mathvista_vpw_rescoring_v2_rollout8",
        "mathvision_cantor_full_304",
        "mathvista_cantor_full_1000",
        "charxiv_cantor_full_1000",
        "math500_cantor_full_500",
    ]


def test_main_accepts_gpu1_v2_priority_then_cantor_task_set(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "gpu1_vpw_rescoring_v2_priority_then_cantor",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvision_vpw_rescoring_v2_rollout10",
        "mathvista_vpw_rescoring_v2_rollout8",
        "mathvision_cantor_full_304",
        "mathvista_cantor_full_1000",
        "charxiv_cantor_full_1000",
        "math500_cantor_full_500",
    ]


def test_aime2025_baseline_then_vpw_tasks_pin_input_rollouts_and_outputs():
    tasks = gpu_queue.aime2025_baseline_then_vpw_tasks(Path("/repo"))
    dataset = "/home/jncsnlp4/SSD2/ZJJ/rStar/data/AIME2025/test_all.json"

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.extra_overrides,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "aime2025_mctsv8_baseline_rollout8",
            "math500",
            "qwen25_7b",
            "mctsv8",
            f"data.input_file={dataset}",
            ("prompt_method.mcts_rollouts=8",),
            "aime2025_qwen25_7b_mctsv8_baseline_rollout8",
            "aime2025_qwen25_7b_mctsv8_baseline_rollout8.log",
            "/repo/newoutput/baseline/AIME2025",
            True,
        ),
        (
            "aime2025_mctsv8_vpw_rollout8",
            "math500",
            "qwen25_7b",
            "mctsv8_vpw",
            f"data.input_file={dataset}",
            ("prompt_method.mcts_rollouts=8",),
            "aime2025_qwen25_7b_mctsv8_vpw_rollout8",
            "aime2025_qwen25_7b_mctsv8_vpw_rollout8.log",
            "/repo/newoutput/mctsv8_vpw/AIME2025",
            True,
        ),
    ]
    assert [
        build_inference_command(
            task,
            python_executable=Path("/env/bin/python"),
            project_root=Path("/repo"),
        )[3:]
        for task in tasks
    ] == [
        [
            "data=math500",
            "llm=qwen25_7b",
            "prompt_method=mctsv8",
            f"data.input_file={dataset}",
            "prompt_method.mcts_rollouts=8",
            "desc=aime2025_qwen25_7b_mctsv8_baseline_rollout8",
            "hydra.run.dir=/repo/newoutput/baseline/AIME2025",
        ],
        [
            "data=math500",
            "llm=qwen25_7b",
            "prompt_method=mctsv8_vpw",
            f"data.input_file={dataset}",
            "prompt_method.mcts_rollouts=8",
            "desc=aime2025_qwen25_7b_mctsv8_vpw_rollout8",
            "hydra.run.dir=/repo/newoutput/mctsv8_vpw/AIME2025",
        ],
    ]


def test_main_accepts_aime2025_baseline_then_vpw_on_gpu_one(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "aime2025_baseline_then_vpw",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "aime2025_mctsv8_baseline_rollout8",
        "aime2025_mctsv8_vpw_rollout8",
    ]


def test_gsm8khard_rollout8_tasks_use_single_modal_model_and_exact_outputs():
    tasks = gpu_queue.gsm8khard_rollout8_baseline_then_vpw_tasks(Path("/repo"))
    dataset = (
        "/home/jncsnlp4/SSD2/ZJJ/rStar/data/GSM8KHARD/"
        "test_seed42_n300.json"
    )

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.extra_overrides,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "gsm8khard_mctsv8_baseline_rollout8_seed42_n300",
            "math500",
            "qwen25_7b",
            "mctsv8",
            f"data.input_file={dataset}",
            ("prompt_method.mcts_rollouts=8",),
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8_baseline_rollout8",
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8_baseline_rollout8.log",
            "/repo/newoutput/baseline_rollout8/GSM8KHARD_seed42_n300",
            True,
        ),
        (
            "gsm8khard_mctsv8_vpw_rollout8_seed42_n300",
            "math500",
            "qwen25_7b",
            "mctsv8_vpw",
            f"data.input_file={dataset}",
            ("prompt_method.mcts_rollouts=8",),
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_rollout8",
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_rollout8.log",
            "/repo/newoutput/mctsv8_vpw_rollout8/GSM8KHARD_seed42_n300",
            True,
        ),
    ]
    assert [
        build_inference_command(
            task,
            python_executable=Path("/env/bin/python"),
            project_root=Path("/repo"),
        )[3:]
        for task in tasks
    ] == [
        [
            "data=math500",
            "llm=qwen25_7b",
            "prompt_method=mctsv8",
            f"data.input_file={dataset}",
            "prompt_method.mcts_rollouts=8",
            "desc=gsm8khard_seed42_n300_qwen25_7b_mctsv8_baseline_rollout8",
            "hydra.run.dir=/repo/newoutput/baseline_rollout8/GSM8KHARD_seed42_n300",
        ],
        [
            "data=math500",
            "llm=qwen25_7b",
            "prompt_method=mctsv8_vpw",
            f"data.input_file={dataset}",
            "prompt_method.mcts_rollouts=8",
            "desc=gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_rollout8",
            "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rollout8/GSM8KHARD_seed42_n300",
        ],
    ]


def test_main_accepts_gsm8khard_rollout8_baseline_then_vpw_on_gpu_one(
    monkeypatch,
):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "gsm8khard_rollout8_baseline_then_vpw",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "gsm8khard_mctsv8_baseline_rollout8_seed42_n300",
        "gsm8khard_mctsv8_vpw_rollout8_seed42_n300",
    ]


def test_v55_rollout6_aime_and_gsm_are_separate_single_task_sets():
    aime_factory = getattr(
        gpu_queue,
        "aime2026_mctsv8_vpw_v5_5_rollout6_tasks",
        None,
    )
    gsm_factory = getattr(
        gpu_queue,
        "gsm8khard_mctsv8_vpw_v5_5_rollout6_tasks",
        None,
    )
    assert aime_factory is not None
    assert gsm_factory is not None

    aime_tasks = aime_factory(Path("/repo"))
    gsm_tasks = gsm_factory(Path("/repo"))

    assert len(aime_tasks) == 1
    assert len(gsm_tasks) == 1
    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.extra_overrides,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in aime_tasks + gsm_tasks
    ] == [
        (
            "aime2026_mctsv8_vpw_v5_5_rollout6",
            "math500",
            "qwen25_7b",
            "mctsv8_vpw_v5_5",
            "data.input_file=/repo/data/AIME2026/test_all.json",
            ("prompt_method.mcts_rollouts=6",),
            "aime2026_qwen25_7b_mctsv8_vpw_v5_5_rollout6",
            "aime2026_qwen25_7b_mctsv8_vpw_v5_5_rollout6.log",
            "/repo/newoutput/mctsv8_vpw_v5_5_rollout6/AIME2026",
            True,
        ),
        (
            "gsm8khard_mctsv8_vpw_v5_5_rollout6_seed42_n300",
            "math500",
            "qwen25_7b",
            "mctsv8_vpw_v5_5",
            (
                "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/"
                "GSM8KHARD/test_seed42_n300.json"
            ),
            ("prompt_method.mcts_rollouts=6",),
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_v5_5_rollout6",
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8_vpw_v5_5_rollout6.log",
            "/repo/newoutput/mctsv8_vpw_v5_5_rollout6/GSM8KHARD_seed42_n300",
            True,
        ),
    ]


def test_main_accepts_two_independent_v55_task_sets_on_gpu_one(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "aime2026_mctsv8_vpw_v5_5_rollout6",
            "--task-set",
            "gsm8khard_mctsv8_vpw_v5_5_rollout6",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "aime2026_mctsv8_vpw_v5_5_rollout6",
        "gsm8khard_mctsv8_vpw_v5_5_rollout6_seed42_n300",
    ]


def test_mctsv8a_rollout6_aime_and_gsm_are_separate_single_task_sets():
    aime_factory = getattr(
        gpu_queue,
        "aime2026_mctsv8a_rollout6_tasks",
        None,
    )
    gsm_factory = getattr(
        gpu_queue,
        "gsm8khard_mctsv8a_rollout6_tasks",
        None,
    )
    assert aime_factory is not None
    assert gsm_factory is not None

    aime_tasks = aime_factory(Path("/repo"))
    gsm_tasks = gsm_factory(Path("/repo"))

    assert len(aime_tasks) == 1
    assert len(gsm_tasks) == 1
    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.extra_overrides,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in aime_tasks + gsm_tasks
    ] == [
        (
            "aime2026_mctsv8a_rollout6",
            "math500",
            "qwen25_7b",
            "mctsv8_a",
            "data.input_file=/repo/data/AIME2026/test_all.json",
            ("prompt_method.mcts_rollouts=6",),
            "aime2026_qwen25_7b_mctsv8a_rollout6",
            "aime2026_qwen25_7b_mctsv8a_rollout6.log",
            "/repo/newoutput/mctsv8_a_qwen25_rollout6/AIME2026",
            True,
        ),
        (
            "gsm8khard_mctsv8a_rollout6_seed42_n300",
            "math500",
            "qwen25_7b",
            "mctsv8_a",
            (
                "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/"
                "GSM8KHARD/test_seed42_n300.json"
            ),
            ("prompt_method.mcts_rollouts=6",),
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8a_rollout6",
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8a_rollout6.log",
            "/repo/newoutput/mctsv8_a_qwen25_rollout6/GSM8KHARD_seed42_n300",
            True,
        ),
    ]


def test_main_accepts_two_independent_mctsv8a_task_sets_on_gpu_one(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "aime2026_mctsv8a_rollout6",
            "--task-set",
            "gsm8khard_mctsv8a_rollout6",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "aime2026_mctsv8a_rollout6",
        "gsm8khard_mctsv8a_rollout6_seed42_n300",
    ]


def test_mathvista_rollout6_tasks_use_identical_full_data_model_and_protected_outputs():
    tasks = gpu_queue.mathvista_rollout6_baseline_then_vpw_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "mathvista_mctsv8_baseline_rollout6",
            "mathvista",
            "qwen25vl_7b",
            "mctsv8",
            "data.input_file=testmini.json",
            "mathvista_qwen25vl_mctsv8_baseline_rollout6",
            "mathvista_qwen25vl_mctsv8_baseline_rollout6.log",
            "/repo/newoutput/baseline_rollout6/mathvista",
            True,
        ),
        (
            "mathvista_mctsv8_vpw_rollout6",
            "mathvista",
            "qwen25vl_7b",
            "mctsv8_vpw",
            "data.input_file=testmini.json",
            "mathvista_qwen25vl_mctsv8_vpw_rollout6",
            "mathvista_qwen25vl_mctsv8_vpw_rollout6.log",
            "/repo/newoutput/mctsv8_vpw_rollout6/mathvista",
            True,
        ),
    ]
    assert [
        build_inference_command(
            task,
            python_executable=Path("/env/bin/python"),
            project_root=Path("/repo"),
        )[3:]
        for task in tasks
    ] == [
        [
            "data=mathvista",
            "llm=qwen25vl_7b",
            "prompt_method=mctsv8",
            "data.input_file=testmini.json",
            "prompt_method.mcts_rollouts=6",
            "desc=mathvista_qwen25vl_mctsv8_baseline_rollout6",
            "hydra.run.dir=/repo/newoutput/baseline_rollout6/mathvista",
        ],
        [
            "data=mathvista",
            "llm=qwen25vl_7b",
            "prompt_method=mctsv8_vpw",
            "data.input_file=testmini.json",
            "prompt_method.mcts_rollouts=6",
            "desc=mathvista_qwen25vl_mctsv8_vpw_rollout6",
            "hydra.run.dir=/repo/newoutput/mctsv8_vpw_rollout6/mathvista",
        ],
    ]


def test_main_accepts_mathvista_rollout6_baseline_then_vpw_on_gpu_one(
    monkeypatch,
):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "mathvista_rollout6_baseline_then_vpw",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvista_mctsv8_baseline_rollout6",
        "mathvista_mctsv8_vpw_rollout6",
    ]


def test_unpruned_baseline_recovery_tasks_use_exact_order_inputs_and_outputs():
    tasks = gpu_queue.unpruned_baseline_recovery_tasks(Path("/repo"))

    assert [
        (
            task.name,
            task.data_config,
            task.llm_config,
            task.prompt_method,
            task.input_override,
            task.extra_overrides,
            task.desc,
            task.log_name,
            task.output_dir,
            task.require_empty_output_dir,
        )
        for task in tasks
    ] == [
        (
            "mathvista_mctsv8a_unpruned_rollout6",
            "mathvista",
            "qwen25vl_7b",
            "mctsv8_a",
            "data.input_file=testmini.json",
            ("prompt_method.mcts_rollouts=6",),
            "mathvista_qwen25vl_mctsv8a_unpruned_rollout6",
            "mathvista_qwen25vl_mctsv8a_unpruned_rollout6.log",
            "/repo/newoutput/baseline_unpruned_rollout6/mathvista",
            True,
        ),
        (
            "gsm8khard_mctsv8a_unpruned_rollout8_seed42_n300",
            "math500",
            "qwen25_7b",
            "mctsv8_a",
            (
                "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/"
                "GSM8KHARD/test_seed42_n300.json"
            ),
            ("prompt_method.mcts_rollouts=8",),
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8a_unpruned_rollout8",
            "gsm8khard_seed42_n300_qwen25_7b_mctsv8a_unpruned_rollout8.log",
            "/repo/newoutput/baseline_unpruned_rollout8/"
            "GSM8KHARD_seed42_n300",
            True,
        ),
        (
            "mathvision_mctsv8a_unpruned_rollout8",
            "mathvision",
            "qwen25vl_7b",
            "mctsv8_a",
            "data.input_file=testmini.jsonl",
            ("prompt_method.mcts_rollouts=8",),
            "mathvision_qwen25vl_mctsv8a_unpruned_rollout8",
            "mathvision_qwen25vl_mctsv8a_unpruned_rollout8.log",
            "/repo/newoutput/baseline_unpruned_rollout8/mathvision",
            True,
        ),
        (
            "math500_mctsv8a_unpruned_rollout8",
            "math500",
            "qwen25_7b",
            "mctsv8_a",
            (
                "data.input_file=/home/jncsnlp4/SSD2/ZJJ/rStar/data/"
                "MATH/test_all.json"
            ),
            ("prompt_method.mcts_rollouts=8",),
            "math500_qwen25_7b_mctsv8a_unpruned_rollout8",
            "math500_qwen25_7b_mctsv8a_unpruned_rollout8.log",
            "/repo/newoutput/baseline_unpruned_rollout8/math500",
            True,
        ),
        (
            "charxiv_mctsv8a_unpruned_rollout8",
            "charxiv",
            "qwen25vl_7b",
            "mctsv8_a",
            "data.split=val",
            ("prompt_method.mcts_rollouts=8",),
            "charxiv_qwen25vl_mctsv8a_unpruned_rollout8",
            "charxiv_qwen25vl_mctsv8a_unpruned_rollout8.log",
            "/repo/newoutput/baseline_unpruned_rollout8/charxiv",
            True,
        ),
    ]
    assert all("aime" not in task.name.lower() for task in tasks)


def test_main_accepts_unpruned_baseline_recovery_on_gpu_one(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "unpruned_baseline_recovery",
            "--gpu-index",
            "1",
        ],
    )

    try:
        gpu_queue.main()
    except SystemExit as error:
        assert error.code == 0

    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvista_mctsv8a_unpruned_rollout6",
        "gsm8khard_mctsv8a_unpruned_rollout8_seed42_n300",
        "mathvision_mctsv8a_unpruned_rollout8",
        "math500_mctsv8a_unpruned_rollout8",
        "charxiv_mctsv8a_unpruned_rollout8",
    ]


def test_math500_level4_v3_handoff_runs_before_pending_charxiv():
    tasks = gpu_queue.math500_level4_v3_then_charxiv_tasks(Path("/repo"))

    assert [task.name for task in tasks] == [
        "math500_level4_mctsv8_vpw_v3_rollout8",
        "charxiv_mctsv8a_unpruned_rollout8",
    ]
    v3 = tasks[0]
    assert v3.data_config == "math500"
    assert v3.prompt_method == "mctsv8_vpw_v3"
    assert v3.llm_config == "qwen25_7b"
    assert v3.input_override == (
        "data.input_file=/repo/data/MATH/math500_level4.json"
    )
    assert v3.extra_overrides == ("prompt_method.mcts_rollouts=8",)
    assert v3.output_dir == (
        "/repo/newoutput/mctsv8_vpw_v3_rollout8/math500_level4"
    )
    assert v3.require_empty_output_dir


def test_mathvision_v41_queue_runs_before_resumable_charxiv():
    tasks = gpu_queue.mathvision_v41_then_charxiv_tasks(Path("/repo"))

    assert [task.name for task in tasks] == [
        "mathvision_mctsv8_vpw_v4_1_rollout8",
        "charxiv_mctsv8a_unpruned_rollout8",
    ]
    mathvision, charxiv = tasks
    assert (
        mathvision.data_config,
        mathvision.llm_config,
        mathvision.prompt_method,
        mathvision.input_override,
        mathvision.extra_overrides,
        mathvision.output_dir,
        mathvision.require_empty_output_dir,
    ) == (
        "mathvision",
        "qwen25vl_7b",
        "mctsv8_vpw_v4_1",
        "data.input_file=testmini.jsonl",
        ("prompt_method.mcts_rollouts=8",),
        "/repo/newoutput/mctsv8_vpw_v4_1_rollout8/mathvision",
        True,
    )
    assert charxiv.require_empty_output_dir is False


def test_main_accepts_mathvision_v41_queue_on_gpu_one(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr("sys.argv", [
        "gpu_queue.py", "--task-set", "mathvision_v41_then_charxiv", "--gpu-index", "1"
    ])

    with pytest.raises(SystemExit) as exit_info:
        gpu_queue.main()
    assert exit_info.value.code == 0
    assert captured["target_gpu_index"] == 1
    assert [task.name for task in captured["tasks"]] == [
        "mathvision_mctsv8_vpw_v4_1_rollout8",
        "charxiv_mctsv8a_unpruned_rollout8",
    ]


def test_v55_qwen25vl_multimodal_smoke_and_full_tasks_are_exact_and_protected():
    smoke_factory = getattr(
        gpu_queue, "v55_qwen25vl_multimodal_smoke_tasks", None
    )
    full_factory = getattr(
        gpu_queue, "v55_qwen25vl_multimodal_full_tasks", None
    )
    assert smoke_factory is not None
    assert full_factory is not None

    smoke = smoke_factory(Path("/repo"))
    full = full_factory(Path("/repo"))
    assert [task.name for task in smoke] == [
        "mathvision_mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke",
        "mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke",
    ]
    assert [task.name for task in full] == [
        "mathvision_mctsv8_vpw_v5_5_qwen25vl_rollout6",
        "mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6",
    ]
    assert all(task.data_config == name for task, name in zip(smoke, ("mathvision", "mathvista")))
    assert all(task.data_config == name for task, name in zip(full, ("mathvision", "mathvista")))
    assert all(task.llm_config == "qwen25vl_7b" for task in smoke + full)
    assert all(task.prompt_method == "mctsv8_vpw_v5_5" for task in smoke + full)
    assert [task.input_override for task in smoke + full] == [
        "data.input_file=testmini.jsonl",
        "data.input_file=testmini.json",
        "data.input_file=testmini.jsonl",
        "data.input_file=testmini.json",
    ]
    assert [task.extra_overrides for task in smoke] == [
        ("prompt_method.mcts_rollouts=6", "+data.max_samples=1"),
        ("prompt_method.mcts_rollouts=6", "+data.max_samples=1"),
    ]
    assert [task.extra_overrides for task in full] == [
        ("prompt_method.mcts_rollouts=6",),
        ("prompt_method.mcts_rollouts=6",),
    ]
    assert [task.output_dir for task in smoke] == [
        "/repo/newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke/mathvision",
        "/repo/newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke/mathvista",
    ]
    assert [task.output_dir for task in full] == [
        "/repo/newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6/mathvision",
        "/repo/newoutput/mctsv8_vpw_v5_5_qwen25vl_rollout6/mathvista",
    ]
    assert all(task.require_empty_output_dir for task in smoke + full)


@pytest.mark.parametrize(
    ("task_set", "expected_names"),
    [
        (
            "v55_qwen25vl_multimodal_smoke",
            [
                "mathvision_mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke",
                "mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6_smoke",
            ],
        ),
        (
            "v55_qwen25vl_multimodal_full",
            [
                "mathvision_mctsv8_vpw_v5_5_qwen25vl_rollout6",
                "mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6",
            ],
        ),
    ],
)
def test_main_accepts_v55_qwen25vl_multimodal_task_sets_on_gpu_zero(
    monkeypatch, task_set, expected_names
):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gpu_queue.py", "--task-set", task_set, "--gpu-index", "0"],
    )

    with pytest.raises(SystemExit) as exit_info:
        gpu_queue.main()

    assert exit_info.value.code == 0
    assert captured["target_gpu_index"] == 0
    assert [task.name for task in captured["tasks"]] == expected_names


def test_gpu0_handoff_runs_mctsv8a_mathvision_before_v55_mathvista():
    factory = getattr(
        gpu_queue,
        "gpu0_mctsv8a_mathvision_then_v55_mathvista_tasks",
        None,
    )
    assert factory is not None

    tasks = factory(Path("/repo"))
    assert [task.name for task in tasks] == [
        "mathvision_mctsv8a_qwen25vl_rollout6",
        "mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6",
    ]
    mathvision, mathvista = tasks
    assert (
        mathvision.data_config,
        mathvision.llm_config,
        mathvision.prompt_method,
        mathvision.input_override,
        mathvision.extra_overrides,
        mathvision.output_dir,
        mathvision.require_empty_output_dir,
    ) == (
        "mathvision",
        "qwen25vl_7b",
        "mctsv8_a",
        "data.input_file=testmini.jsonl",
        ("prompt_method.mcts_rollouts=6",),
        "/repo/newoutput/mctsv8_a_qwen25vl_rollout6/mathvision",
        True,
    )
    assert mathvista == gpu_queue.v55_qwen25vl_multimodal_full_tasks(
        Path("/repo")
    )[1]


def test_main_accepts_gpu0_mctsv8a_mathvision_handoff_queue(monkeypatch):
    captured = {}

    def fake_run_queue(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(gpu_queue, "run_queue", fake_run_queue)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_queue.py",
            "--task-set",
            "gpu0_mctsv8a_mathvision_then_v55_mathvista",
            "--gpu-index",
            "0",
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        gpu_queue.main()

    assert exit_info.value.code == 0
    assert captured["target_gpu_index"] == 0
    assert [task.name for task in captured["tasks"]] == [
        "mathvision_mctsv8a_qwen25vl_rollout6",
        "mathvista_mctsv8_vpw_v5_5_qwen25vl_rollout6",
    ]
