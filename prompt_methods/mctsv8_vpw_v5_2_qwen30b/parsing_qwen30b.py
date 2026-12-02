"""
Qwen30B-specific parsing functions.
More flexible parsing to handle Qwen30B's output variations.
"""
import re
import json
from pathlib import Path

# Debug log file - use relative path
DEBUG_LOG_FILE = Path("qwen30b_debug.jsonl")

def _log_parsing_attempt(response, depth, question, answer, solver_type):
    """Log parsing attempts for debugging."""
    try:
        with open(DEBUG_LOG_FILE, "a", encoding="utf-8") as f:
            log_entry = {
                "depth": depth,
                "response_length": len(response),
                "response_preview": response[:500],  # First 500 chars
                "response_end": response[-200:] if len(response) > 200 else response,  # Last 200 chars
                "parsed_question": question,
                "parsed_answer": answer,
                "solver_type": solver_type,
                "success": bool(question and answer)
            }
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    except:
        pass  # Don't let logging break the actual parsing

def _parse_candidate_response_qwen30b(response, depth):
    """
    Parse candidate response for Qwen30B.
    More flexible than the original to handle Qwen30B's formatting.
    """
    # DEBUG: Print to console
    print(f"\n{'='*70}")
    print(f"[QWEN30B DEBUG] Parsing depth {depth}")
    print(f"[QWEN30B DEBUG] Response length: {len(response)}")
    print(f"[QWEN30B DEBUG] First 300 chars:\n{response[:300]}")
    print(f"[QWEN30B DEBUG] Last 200 chars:\n{response[-200:]}")
    print(f"{'='*70}\n")

    # Try multiple patterns for sub-question
    question_patterns = [
        f"Sub-question {depth}:",
        f"Sub-question {depth}：",  # Chinese colon
        f"Subquestion {depth}:",
        f"Question {depth}:",
    ]

    # Try multiple patterns for answer
    answer_patterns = [
        f"Answer {depth}:",
        f"Answer {depth}：",  # Chinese colon
        f"Solution {depth}:",
        f"Response {depth}:",
    ]

    # Find question marker
    start = -1
    used_q_marker = None
    for marker in question_patterns:
        pos = response.rfind(marker)
        if pos >= 0 and (start < 0 or pos > start):
            start = pos
            used_q_marker = marker

    if start < 0:
        print(f"[QWEN30B DEBUG] [ERROR] No question marker found")
        # Log failed parsing
        _log_parsing_attempt(response, depth, "", "", "")
        return "", "", ""

    # Find answer marker
    answer_start = -1
    used_a_marker = None
    for marker in answer_patterns:
        pos = response.find(marker, start)
        if pos >= 0 and (answer_start < 0 or pos < answer_start):
            answer_start = pos
            used_a_marker = marker

    if answer_start < 0:
        print(f"[QWEN30B DEBUG] [ERROR] No answer marker found (found question marker: {used_q_marker})")
        # Log failed parsing
        _log_parsing_attempt(response, depth, "", "", "")
        return "", "", ""

    # Extract question and answer
    question = response[start + len(used_q_marker):answer_start].strip()
    answer = response[answer_start + len(used_a_marker):].strip()

    print(f"[QWEN30B DEBUG] [OK] Parsed successfully!")
    print(f"[QWEN30B DEBUG] Question: {question[:100]}")
    print(f"[QWEN30B DEBUG] Answer: {answer[:100]}")

    # Extract solver type
    solver_type = ""
    if question.startswith("[Type ") and "]" in question:
        try:
            prefix, question = question.split("]", 1)
            solver_type = prefix.replace("[Type ", "").strip().upper()
        except:
            pass

    # Fallback type if not found
    if solver_type not in {"A", "B", "C"}:
        # Simple heuristic
        if any(word in question.lower() for word in ["how many", "count", "number of"]):
            solver_type = "A"
        elif any(word in question.lower() for word in ["solve", "equation", "express"]):
            solver_type = "B"
        else:
            solver_type = "C"

    # Log successful parsing
    _log_parsing_attempt(response, depth, question, answer, solver_type)

    return question.strip(), answer, solver_type


def _parse_final_answer_qwen30b(text):
    """
    Extract final answer from Qwen30B's response.
    Handles both "The final answer is X." and LaTeX \boxed{X} formats.
    """
    # Pattern 1: "The final answer is X."
    pattern1 = re.compile(r'[Tt]he final answer is[:\s]+(\d+)', re.IGNORECASE)
    match = pattern1.search(text)
    if match:
        return match.group(1)

    # Pattern 2: LaTeX \boxed{X}
    pattern2 = re.compile(r'\\boxed\{(\d+)\}')
    match = pattern2.search(text)
    if match:
        return match.group(1)

    # Pattern 3: Answer: X at the end
    pattern3 = re.compile(r'[Aa]nswer[:\s]+(\d+)\s*\.?\s*$')
    match = pattern3.search(text)
    if match:
        return match.group(1)

    return None
