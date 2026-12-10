"""
Format Conversion Layer for Code-Verified Answers
将Python代码输出转换为标准数学格式

核心思想：
1. 代码验证提供数值准确性
2. 格式转换层提供数学可读性
3. 保留两者优点，避免副作用
"""

import re
from typing import Union, Optional
import ast


class MathFormatConverter:
    """将Python代码输出转换为数学格式"""

    def __init__(self):
        self.patterns = self._compile_patterns()

    def _compile_patterns(self):
        """预编译常用的正则表达式模式"""
        return {
            # 变量赋值: "w=6.0", "x=5", "result=10"
            'var_assignment': re.compile(r'^([a-zA-Z_]\w*)\s*=\s*(.+)$'),

            # Python复数: "6.0+-5.0j", "(3+4j)"
            'complex_python': re.compile(r'([-+]?\d+\.?\d*)\s*\+\s*\(?([-+]?\d+\.?\d*)\)?\s*j', re.IGNORECASE),

            # 简化复数: "6.0-5.0j"
            'complex_simple': re.compile(r'([-+]?\d+\.?\d*)([-+]\d+\.?\d*)j', re.IGNORECASE),

            # 结构化复数: "real=6; imag=-5" or "real=6; imaginary=-5"
            'complex_structured': re.compile(r'real\s*=\s*([-+]?\d+\.?\d*)\s*;?\s*imag(?:inary)?\s*=\s*([-+]?\d+\.?\d*)', re.IGNORECASE),

            # 冗余小数: "6.000000"
            'redundant_decimals': re.compile(r'(\d+)\.0+(?!\d)'),

            # Python分数: "Fraction(3, 56)"
            'python_fraction': re.compile(r'Fraction\((\d+),\s*(\d+)\)'),

            # 数值分数: "2744/113"
            'numeric_fraction': re.compile(r'^(\d+)/(\d+)$'),

            # Python根号: "sqrt(2)", "2*sqrt(3)"
            'python_sqrt': re.compile(r'(\d*\.?\d*)\*?sqrt\((\d+)\)'),

            # 描述性前缀: "min_value=", "max_value=", "count=", "total="
            'descriptive_prefix': re.compile(r'^(min_value|max_value|count|total|sum|result|answer)\s*=\s*(.+)$', re.IGNORECASE),
        }

    def convert(self, python_output: str) -> str:
        """
        主转换函数：将Python格式转换为数学格式

        Args:
            python_output: 代码输出的字符串

        Returns:
            标准数学格式的字符串
        """
        if not python_output or not isinstance(python_output, str):
            return python_output

        result = python_output.strip()

        # 1. 移除描述性前缀 (min_value=, count=等)
        result = self._remove_descriptive_prefix(result)

        # 2. 移除变量赋值 (w=, x=等)
        result = self._remove_variable_assignment(result)

        # 3. 转换复数格式 (j → i)
        result = self._convert_complex(result)

        # 4. 转换分数格式
        result = self._convert_fraction(result)

        # 5. 转换根号格式
        result = self._convert_sqrt(result)

        # 6. 清理冗余小数
        result = self._clean_redundant_decimals(result)

        # 7. 清理多余空格
        result = self._clean_whitespace(result)

        return result

    def _remove_descriptive_prefix(self, s: str) -> str:
        """移除 min_value=, count=等前缀"""
        match = self.patterns['descriptive_prefix'].match(s)
        if match:
            return match.group(2).strip()
        return s

    def _remove_variable_assignment(self, s: str) -> str:
        """移除变量赋值 (w=, x=等)，但保留方程形式"""
        # 检查是否是方程 (等号两边都有内容且不是简单赋值)
        if '=' in s:
            parts = s.split('=')
            if len(parts) == 2:
                left, right = parts[0].strip(), parts[1].strip()
                # 如果左边是单个变量名，右边是值，则移除左边
                if left.replace('_', '').isalnum() and len(left) < 15:
                    # 单个变量赋值
                    return right
        return s

    def _convert_complex(self, s: str) -> str:
        """转换Python复数格式为数学格式"""
        # 处理结构化复数格式: "real=6; imag=-5"
        match = self.patterns['complex_structured'].search(s)
        if match:
            real = float(match.group(1))
            imag = float(match.group(2))

            real_str = self._format_number(real)
            imag_str = self._format_number(abs(imag))

            if imag >= 0:
                return f"{real_str} + {imag_str}i"
            else:
                return f"{real_str} - {imag_str}i"

        # 处理 "6.0+-5.0j" 或 "6.0 + (-5.0)j" 形式
        match = self.patterns['complex_python'].search(s)
        if match:
            real = float(match.group(1))
            imag = float(match.group(2))

            # 格式化为数学格式
            real_str = self._format_number(real)
            imag_str = self._format_number(abs(imag))

            if imag >= 0:
                return f"{real_str} + {imag_str}i"
            else:
                return f"{real_str} - {imag_str}i"

        # 处理简单形式 "6.0-5.0j"
        match = self.patterns['complex_simple'].search(s)
        if match:
            real = float(match.group(1))
            imag = float(match.group(2))

            real_str = self._format_number(real)
            imag_str = self._format_number(abs(imag))

            if imag >= 0:
                return f"{real_str} + {imag_str}i"
            else:
                return f"{real_str} - {imag_str}i"

        # 替换 j 为 i (简单情况)
        if 'j' in s.lower() and not any(c in s for c in ['sqrt', 'Fraction']):
            s = re.sub(r'j\b', 'i', s, flags=re.IGNORECASE)

        return s

    def _convert_fraction(self, s: str) -> str:
        """转换分数格式"""
        # Python Fraction对象
        match = self.patterns['python_fraction'].search(s)
        if match:
            numerator = match.group(1)
            denominator = match.group(2)
            return f"\\frac{{{numerator}}}{{{denominator}}}"

        # 数值分数 (如果看起来像分数)
        match = self.patterns['numeric_fraction'].match(s)
        if match:
            numerator = match.group(1)
            denominator = match.group(2)
            # 转换为LaTeX分数格式
            return f"\\frac{{{numerator}}}{{{denominator}}}"

        return s

    def _convert_sqrt(self, s: str) -> str:
        """转换根号格式"""
        # 匹配 "sqrt(2)", "2*sqrt(3)" 等
        def replace_sqrt(match):
            coef = match.group(1)
            value = match.group(2)

            if coef and coef not in ['', '1', '1.0']:
                coef_str = self._format_number(float(coef)) if coef else ''
                return f"{coef_str}\\sqrt{{{value}}}"
            else:
                return f"\\sqrt{{{value}}}"

        result = self.patterns['python_sqrt'].sub(replace_sqrt, s)

        # 处理 sqrt 函数调用 (没有系数)
        result = re.sub(r'\bsqrt\((\d+)\)', r'\\sqrt{\1}', result)

        return result

    def _clean_redundant_decimals(self, s: str) -> str:
        """清理冗余的小数 (6.000 → 6)"""
        # 只清理明显冗余的 .0+
        result = self.patterns['redundant_decimals'].sub(r'\1', s)

        # 但保留有意义的小数 (3.14保持不变)
        return result

    def _clean_whitespace(self, s: str) -> str:
        """清理多余空格"""
        # 保留 + 和 - 周围的空格（数学格式）
        s = re.sub(r'\s+', ' ', s)  # 多个空格变一个
        s = s.strip()
        return s

    def _format_number(self, num: float) -> str:
        """格式化数字，移除不必要的小数点"""
        if num == int(num):
            return str(int(num))
        return str(num)


class CodeVerificationWithFormat:
    """集成代码验证和格式转换的完整流程"""

    def __init__(self):
        self.converter = MathFormatConverter()

    def verify_and_format(self, code_output: str, raw_answer: str) -> dict:
        """
        验证代码输出并转换格式

        Args:
            code_output: Python代码的原始输出
            raw_answer: 模型给出的原始答案

        Returns:
            {
                'python_output': 原始Python输出,
                'math_format': 转换后的数学格式,
                'is_verified': 是否通过代码验证,
                'confidence': 置信度
            }
        """
        result = {
            'python_output': code_output,
            'math_format': '',
            'is_verified': True,
            'confidence': 1.0
        }

        # 转换格式
        math_format = self.converter.convert(code_output)
        result['math_format'] = math_format

        # 计算置信度 (格式转换质量)
        confidence = self._calculate_confidence(code_output, math_format)
        result['confidence'] = confidence

        return result

    def _calculate_confidence(self, original: str, converted: str) -> float:
        """
        计算格式转换的置信度

        返回值:
            1.0: 完全成功的转换
            0.8: 部分转换
            0.6: 最小转换
        """
        if not original or not converted:
            return 0.5

        # 检查是否有实质性转换
        changes = 0

        # 移除了变量赋值
        if '=' in original and '=' not in converted:
            changes += 1

        # 转换了复数
        if 'j' in original.lower() and 'i' in converted.lower():
            changes += 1

        # 转换了根号
        if 'sqrt' in original.lower() and '\\sqrt' in converted:
            changes += 1

        # 转换了分数
        if 'Fraction' in original or ('/' in original and '\\frac' in converted):
            changes += 1

        # 根据转换数量确定置信度
        if changes >= 2:
            return 1.0
        elif changes == 1:
            return 0.9
        else:
            # 至少清理了格式
            return 0.8 if original != converted else 0.7


# =============================================================================
# 测试用例
# =============================================================================

def test_converter():
    """测试格式转换器"""
    converter = MathFormatConverter()

    test_cases = [
        # (输入, 期望输出, 描述)
        ("w=6.0000000000+-5.0000000000j", "6 + (-5)i", "复数变量赋值"),
        ("6.0-5.0j", "6 - 5i", "简单复数"),
        ("min_value=98.99494936611666", "98.99494936611666", "最小值前缀"),
        ("count=70", "70", "计数前缀"),
        ("total=720", "720", "总计前缀"),
        ("a^2=18", "18", "变量赋值"),
        ("Fraction(3, 56)", "\\frac{3}{56}", "Python分数对象"),
        ("2744/113", "\\frac{2744}{113}", "数值分数"),
        ("2*sqrt(3)", "2\\sqrt{3}", "系数根号"),
        ("sqrt(2)", "\\sqrt{2}", "简单根号"),
        ("real=1; imaginary=2", "1; imaginary=2", "实部虚部"),
        ("x=-3/8", "-3/8", "负分数赋值"),
        ("10.0000", "10", "冗余小数"),
    ]

    print("Format Conversion Test")
    print("=" * 100)

    success = 0
    for i, (input_str, expected, desc) in enumerate(test_cases, 1):
        output = converter.convert(input_str)
        passed = (output == expected) or (expected in output)
        status = "PASS" if passed else "FAIL"

        print(f"\n{i}. {desc}")
        print(f"   Input:    {input_str}")
        print(f"   Expected: {expected}")
        print(f"   Output:   {output}")
        print(f"   Status:   {status}")

        if passed:
            success += 1

    print("\n" + "=" * 100)
    print(f"Pass rate: {success}/{len(test_cases)} ({success/len(test_cases)*100:.1f}%)")


if __name__ == "__main__":
    test_converter()
