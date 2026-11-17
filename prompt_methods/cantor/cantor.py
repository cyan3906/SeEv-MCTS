import json
import re

from .prompts import (
    EXECUTION_EXPERTS,
    EXPERT_PROMPT,
    EXPERTS,
    FINAL_FUSION_PROMPT,
    PLANNER_PROMPT,
    SYNTHESIS_PROMPT,
    VERIFICATION_PROMPT,
    expert_catalog_text,
)


SYSTEM_PROMPT = (
    "You are a precise multimodal mathematical reasoning assistant. "
    "Follow the requested stage and output format exactly."
)

VISUAL_EXPERTS = {"visual_text", "diagram", "chart", "visual_pattern"}


def build_messages(model, prompt, image_url):
    """Build the native chat content expected by current VReST adapters."""
    llm_cfg = getattr(model, "llm_cfg", None)
    model_name = getattr(llm_cfg, "name", "")
    text_only = bool(getattr(llm_cfg, "text_only", False)) or not image_url

    if text_only:
        user_content = prompt
    elif model_name.startswith("Qwen3-VL-"):
        user_content = [
            {"type": "image", "image": image_url},
            {"type": "text", "text": prompt},
        ]
    else:
        user_content = [
            {"type": "image_url", "image_url": image_url},
            {"type": "text", "text": prompt},
        ]

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_json_object(text):
    """Return the first JSON object embedded in a model response."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _fallback_tasks(has_image):
    names = EXECUTION_EXPERTS if has_image else (
        "geometry",
        "algebra_function",
        "discrete_math",
    )
    return [
        {
            "expert": name,
            "task": "Independently analyze the problem using this expert capability.",
        }
        for name in names
    ]


def parse_plan(text, has_image):
    """Validate a planner response and reserve the verifier for the check stage."""
    value = parse_json_object(text)
    if not value or not isinstance(value.get("tasks"), list):
        return {
            "analysis": "Planner output was malformed; using safe fallback experts.",
            "tasks": _fallback_tasks(has_image),
            "used_fallback": True,
        }

    tasks = []
    selected = set()
    for item in value["tasks"]:
        if not isinstance(item, dict):
            continue
        expert = item.get("expert")
        task = item.get("task")
        if expert not in EXECUTION_EXPERTS or expert in selected:
            continue
        if not has_image and expert in VISUAL_EXPERTS:
            continue
        if not isinstance(task, str) or not task.strip():
            continue
        selected.add(expert)
        tasks.append({"expert": expert, "task": task.strip()})

    if not tasks:
        return {
            "analysis": "Planner selected no valid experts; using safe fallback experts.",
            "tasks": _fallback_tasks(has_image),
            "used_fallback": True,
        }

    analysis = value.get("analysis", "")
    return {
        "analysis": analysis.strip() if isinstance(analysis, str) else "",
        "tasks": tasks,
        "used_fallback": False,
    }


def _response_text(response):
    value = response.get("response", response) if isinstance(response, dict) else response
    if isinstance(value, list):
        value = value[0] if value else ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value).strip()


def _call_model(model, prompt, image_url):
    response = model.get_response(
        messages=build_messages(model, prompt, image_url),
        json_format=None,
    )
    return _response_text(response)


def _structured_or_raw(raw, defaults=None):
    value = parse_json_object(raw)
    if value is not None:
        return value
    result = dict(defaults or {})
    result["raw_response"] = raw
    return result


def _answer_from_result(result, raw):
    answer = result.get("final_answer") if isinstance(result, dict) else None
    if answer is not None and str(answer).strip():
        return str(answer).strip()
    matches = re.findall(
        r"(?:final\s+)?answer\s*(?:is|:)\s*([^\n]+)",
        raw,
        flags=re.IGNORECASE,
    )
    if matches:
        return matches[-1].strip().strip(".,;: ")
    return raw.strip()


def cantor_forward(query, img_path, model):
    """Run capability routing, expert execution, checking, and final fusion."""
    planner_raw = _call_model(
        model,
        PLANNER_PROMPT.format(catalog=expert_catalog_text(), question=query),
        img_path,
    )
    plan = parse_plan(planner_raw, has_image=bool(img_path))

    expert_results = []
    for task in plan["tasks"]:
        expert_key = task["expert"]
        spec = EXPERTS[expert_key]
        expert_raw = _call_model(
            model,
            EXPERT_PROMPT.format(
                title=spec["title"],
                expert_key=expert_key,
                description=spec["description"],
                question=query,
                analysis=plan["analysis"],
                task=task["task"],
            ),
            img_path,
        )
        expert_results.append(
            {
                "expert": expert_key,
                "title": spec["title"],
                "task": task["task"],
                "result": _structured_or_raw(expert_raw),
            }
        )

    evidence = json.dumps(expert_results, ensure_ascii=False, indent=2)
    draft_raw = _call_model(
        model,
        SYNTHESIS_PROMPT.format(question=query, expert_results=evidence),
        img_path,
    )
    draft = _structured_or_raw(
        draft_raw,
        defaults={"reasoning": "", "final_answer": ""},
    )

    verification_raw = _call_model(
        model,
        VERIFICATION_PROMPT.format(
            question=query,
            expert_results=evidence,
            draft=json.dumps(draft, ensure_ascii=False, indent=2),
        ),
        img_path,
    )
    verification = _structured_or_raw(
        verification_raw,
        defaults={
            "status": "revise",
            "issues": ["Verifier output was malformed; re-check the full solution."],
            "checked_answer": "",
        },
    )

    final_raw = _call_model(
        model,
        FINAL_FUSION_PROMPT.format(
            question=query,
            expert_results=evidence,
            draft=json.dumps(draft, ensure_ascii=False, indent=2),
            verification=json.dumps(verification, ensure_ascii=False, indent=2),
        ),
        img_path,
    )
    final_result = _structured_or_raw(
        final_raw,
        defaults={"reasoning": "", "final_answer": ""},
    )
    answer = _answer_from_result(final_result, final_raw)

    return {
        "response": answer,
        "cantor_trace": {
            "plan": plan,
            "selected_experts": [task["expert"] for task in plan["tasks"]],
            "expert_results": expert_results,
            "draft": draft,
            "verification": verification,
            "final": final_result,
        },
    }
