"""
便捷测试脚本：48个不明确任务 + 无代码验证

用法：
  python scripts/run_unclear_no_code.py --model qwen30b

快速测试代码验证的影响
"""

import sys
from pathlib import Path

# 设置命令行参数
sys.argv = [
    'run_v5_4_math500_level5_full.py',
    '--model', 'qwen30b',
    '--rollouts', '6',
    '--workers', '4',
    '--no-code',  # 禁用代码验证
    '--filter-ids', 'unclear_task_ids.txt',  # 只跑48题
    '--output-suffix', '_unclear_no_code'  # 输出到单独目录
]

# 检查是否有命令行参数
if len(sys.argv) > 1 and '--model' in sys.argv:
    # 用户提供了参数，使用用户的参数
    pass

# 导入并运行主脚本
print("="*80)
print("测试配置：48个不明确任务 + 无代码验证")
print("="*80)
print("预期对比：")
print("  有代码：39.6% (19/48)")
print("  无代码：? (预测 > 45%)")
print("="*80)
print()

exec(open('scripts/run_v5_4_math500_level5_full.py').read())
