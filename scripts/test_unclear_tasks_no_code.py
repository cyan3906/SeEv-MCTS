"""
Test script: Run 48 "unclear" tasks WITHOUT code verification
Compare performance: code (39.6%) vs no-code (?)

测试目的：验证不明确任务是否真的不需要代码验证
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_v5_4_math500_level5_full import *  # 复用所有函数


def load_unclear_task_ids():
    """加载48个不明确任务的ID"""
    ids_file = ROOT / "unclear_task_ids.txt"
    if not ids_file.exists():
        raise FileNotFoundError(f"未找到 {ids_file}，请先运行ID提取脚本")

    with open(ids_file, 'r') as f:
        ids = [line.strip() for line in f if line.strip()]

    return ids


def main():
    p = argparse.ArgumentParser(description="Test 48 unclear tasks WITHOUT code")
    p.add_argument("--model", required=True, choices=["deepseek", "qwen30b"],
                   help="model to use")
    p.add_argument("--rollouts", type=int, default=6,
                   help="MCTS rollouts (default: 6)")
    p.add_argument("--workers", type=int, default=4,
                   help="parallel workers (default: 4)")
    args = p.parse_args()

    # 加载不明确任务ID
    unclear_ids = load_unclear_task_ids()
    print(f"加载了 {len(unclear_ids)} 个不明确任务")
    print(f"样例ID: {unclear_ids[:5]}")
    print()

    # 加载完整数据集
    data_path = ROOT / "data" / "math500_level5.json"
    with open(data_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)

    # 过滤出这48个任务
    unclear_records = []
    for item in all_data:
        item_id = str(item.get("id", ""))
        if item_id in unclear_ids:
            extra = item.get("extra_info") or {}
            unclear_records.append({
                "id": item_id,
                "problem": item["problem"],
                "gold": str(extra.get("answer", "")),
                "subject": extra.get("subject"),
                "level": extra.get("level")
            })

    print(f"从数据集中找到 {len(unclear_records)}/{len(unclear_ids)} 个任务")
    print()

    if len(unclear_records) != len(unclear_ids):
        print("⚠️  警告：部分任务ID未在数据集中找到")
        missing = set(unclear_ids) - {r["id"] for r in unclear_records}
        print(f"缺失ID: {missing}")
        print()

    # 配置
    model_id_map = {"deepseek": "deepseek-reasoner", "qwen30b": "xop3qwen30b"}
    model_id = model_id_map[args.model]

    # 🔥 关键：使用 no_code 配置
    cfg = OmegaConf.load(ROOT / "configs" / "prompt_method" / "mctsv8_vpw_v5_4_no_code.yaml")
    cfg.prompt_method.mcts_rollouts = args.rollouts

    # 输出目录
    output_dir = ROOT / "newoutputs" / f"unclear_tasks_no_code_{args.model}"
    output_dir.mkdir(parents=True, exist_ok=True)
    trees_dir = output_dir / "trees"
    trees_dir.mkdir(exist_ok=True)

    print("="*70)
    print("测试配置")
    print("="*70)
    print(f"任务类型: 不明确任务（之前使用了代码验证）")
    print(f"任务数量: {len(unclear_records)}")
    print(f"模型: {args.model} ({model_id})")
    print(f"配置: mctsv8_vpw_v5_4_no_code (代码验证: 禁用)")
    print(f"Rollouts: {args.rollouts}")
    print(f"输出目录: {output_dir}")
    print("="*70)
    print()

    # 对比基准
    print("对比基准（来自完整实验）:")
    print(f"  这48题使用代码验证: 准确率 39.6% (19/48正确)")
    print(f"  预期无代码验证: 准确率 > 45% ?")
    print()

    response = input("确认开始测试？(y/n) ").strip().lower()
    if response != 'y':
        print("取消测试")
        return

    # 初始化模型
    print(f"初始化模型 {model_id}...")
    from prompt_methods.mctsv8.utils_call import DeepSeekRAPI, Qwen30bAPI

    if args.model == "deepseek":
        model = DeepSeekRAPI(model_id)
    else:
        model = Qwen30bAPI(model_id)

    print(f"模型已初始化: {model}")
    print()

    # 运行测试
    print(f"开始处理 {len(unclear_records)} 个任务...")
    print(f"使用 {args.workers} 个并行workers")
    print()

    # 复用 run_v5_4_math500_level5_full.py 的运行逻辑
    # 这里需要调用相同的处理函数
    # 为了简化，直接调用原脚本的main逻辑，但传入过滤后的数据

    # 保存配置
    config_file = output_dir / "config.json"
    config_data = {
        "method": "mctsv8_vpw_v5_4_no_code",
        "dataset": "math500_level5_unclear_tasks",
        "task_count": len(unclear_records),
        "model": args.model,
        "model_id": model_id,
        "rollouts": args.rollouts,
        "workers": args.workers,
        "code_exec_enabled": False,
        "note": "Testing 48 unclear tasks without code verification"
    }
    config_file.write_text(json.dumps(config_data, indent=2))

    print(f"✅ 配置已保存: {config_file}")
    print()
    print("⚠️  注意：实际运行需要调用完整的MCTS逻辑")
    print("建议：使用修改后的 run_v5_4_math500_level5_full.py")
    print()

    # 保存任务列表
    tasks_file = output_dir / "tasks.json"
    tasks_file.write_text(json.dumps(unclear_records, indent=2, ensure_ascii=False))
    print(f"✅ 任务列表已保存: {tasks_file}")
    print()

    print("="*70)
    print("测试准备完成")
    print("="*70)
    print()
    print("下一步：")
    print("1. 使用以下命令运行完整测试：")
    print(f"   python scripts/run_v5_4_math500_level5_full.py \\")
    print(f"       --model {args.model} \\")
    print(f"       --rollouts {args.rollouts} \\")
    print(f"       --workers {args.workers} \\")
    print(f"       --config mctsv8_vpw_v5_4_no_code \\")
    print(f"       --filter-ids unclear_task_ids.txt")
    print()
    print("或者修改运行脚本以支持这些参数")


if __name__ == "__main__":
    main()
