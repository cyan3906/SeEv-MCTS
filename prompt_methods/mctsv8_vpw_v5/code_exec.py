"""Bounded Python execution for v5 A/B sub-question candidates."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import time
from typing import Any


CODE_ASSIST_PROMPT = """You are a math code solver. Solve this sub-question with Python when possible.
Return exactly one Python fenced block. The program must print the final answer on a line
starting with FINAL_ANSWER=. Do not use files, network, subprocesses, eval, or exec.
Sub-question:
{question}

Existing proposed answer (use it only as context):
{answer}
"""

_ALLOWED_IMPORTS = {
    "math", "cmath", "fractions", "decimal", "itertools", "collections",
    "statistics", "sympy", "numpy",
}
_BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input",
}
_BLOCKED_MODULES = {
    "os", "sys", "subprocess", "socket", "requests", "urllib", "pathlib",
}


def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python|py)?\s*(.*?)```", text or "", re.I | re.S)
    return (match.group(1) if match else "").strip()


def _validate_code(code: str) -> None:
    if not code:
        raise ValueError("no fenced Python code returned")
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
            if any(name not in _ALLOWED_IMPORTS for name in names):
                raise ValueError("blocked import")
        elif isinstance(node, ast.ImportFrom):
            name = (node.module or "").split(".")[0]
            if name not in _ALLOWED_IMPORTS:
                raise ValueError("blocked import")
        elif isinstance(node, ast.Name) and node.id in _BLOCKED_NAMES:
            raise ValueError(f"blocked name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in _BLOCKED_NAMES:
            raise ValueError(f"blocked attribute: {node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(module in node.value for module in _BLOCKED_MODULES):
                raise ValueError("blocked module reference")


def execute_code_response(text: str, timeout_seconds: float = 8.0) -> dict[str, Any]:
    """Extract and execute a model-produced program, returning audit metadata."""
    code = _extract_code(text)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "attempted": True, "success": False, "code": code,
        "stdout": "", "stderr": "", "error": None, "duration_seconds": 0.0,
    }
    try:
        _validate_code(code)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            input="", text=True, capture_output=True, timeout=timeout_seconds,
            env=env, cwd="/tmp",
        )
        result["stdout"] = proc.stdout[-4000:]
        result["stderr"] = proc.stderr[-4000:]
        if proc.returncode != 0:
            result["error"] = f"exit code {proc.returncode}"
            return result
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        final = next((line.split("=", 1)[1].strip() for line in lines if line.startswith("FINAL_ANSWER=")), None)
        if final is None:
            final = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("FINAL_ANSWER:")), None)
        if final is None and lines:
            final = lines[-1]
        if not final:
            result["error"] = "empty stdout"
            return result
        result["final_answer"] = final
        result["success"] = True
        return result
    except subprocess.TimeoutExpired:
        result["error"] = f"timeout after {timeout_seconds}s"
        return result
    except Exception as exc:  # validation and execution diagnostics are persisted
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        result["duration_seconds"] = round(time.perf_counter() - started, 6)
