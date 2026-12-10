#!/usr/bin/env python3
"""
Evaluate Qwen30B with Chain-of-Thought on AMC 2023 dataset
"""

import os
import json
import time
import re
import urllib.request
import urllib.error
from pathlib import Path
from typing import Dict, List, Tuple

# Load .env file
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    with open(env_file, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                os.environ.setdefault(key.strip(), value.strip())

# API Configuration
API_KEY = os.environ.get('QWEN30B_API_KEY')
API_URL = os.environ.get('QWEN30B_API_URL')
MODEL = os.environ.get('QWEN30B_MODEL')

# COT System Prompt
SYSTEM_PROMPT = """You are an expert AI assistant that explains your reasoning step by step. Generate the final answer according to your thought chain.

# Strict Output Format Requirements
1.  You must output **only a valid JSON object** that strictly matches the following structure:
    {
        "chain_of_thought": "Your step-by-step reasoning process, written in natural language, with clear logical connections between each step",
        "final_answer": "The concise, accurate final result of your reasoning"
    }
2.  Ensure the JSON is **syntax error-free** (no trailing commas, correct quotation marks, valid key names).
3.  The `chain_of_thought` field must detail your thinking: what you analyzed first, what rules you applied, how you deduced intermediate conclusions, and why you rejected other possible answers (if applicable).
4.  The `final_answer` field must be a **direct response** to the user's question, avoiding redundant explanations.

Let us think step by step and generate the final answer that complies with the above format strictly."""


def call_api(question: str, max_retries: int = 3) -> Dict:
    """Call Qwen30B API with retries"""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question}
        ],
        "max_tokens": 2048,
        "temperature": 0.7
    }

    for attempt in range(max_retries):
        try:
            data = json.dumps(payload).encode('utf-8')
            req = urllib.request.Request(
                API_URL,
                data=data,
                headers={
                    'Content-Type': 'application/json',
                    'Authorization': f'Bearer {API_KEY}'
                },
                method='POST'
            )

            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode('utf-8'))
                return result

        except urllib.error.HTTPError as e:
            error_body = e.read().decode('utf-8')
            print(f"  HTTP Error {e.code} on attempt {attempt + 1}: {error_body[:200]}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                return {"error": f"HTTP {e.code}", "details": error_body}

        except Exception as e:
            print(f"  Error on attempt {attempt + 1}: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return {"error": str(e)}

    return {"error": "Max retries exceeded"}


def extract_number(text: str) -> float:
    """Extract numerical answer from text"""
    if not text:
        return None

    # Clean the text
    text = str(text).strip()

    # Try to find numbers in the text
    # Match patterns like: 123, 123.45, -123, -123.45
    pattern = r'-?\d+\.?\d*'
    matches = re.findall(pattern, text)

    if matches:
        # Return the last number found (usually the final answer)
        try:
            return float(matches[-1])
        except:
            return None

    return None


def parse_model_response(response: Dict) -> Tuple[str, str, float]:
    """Parse model response and extract COT and answer

    Returns:
        (chain_of_thought, final_answer_text, extracted_number)
    """
    if 'error' in response:
        return None, None, None

    try:
        # Get the content from API response
        content = response['choices'][0]['message']['content']

        # Try to parse as JSON
        try:
            # Find JSON object in the content
            json_match = re.search(r'\{[^{}]*"chain_of_thought"[^{}]*"final_answer"[^{}]*\}', content, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                result = json.loads(json_str)
                cot = result.get('chain_of_thought', '')
                answer_text = result.get('final_answer', '')
                answer_num = extract_number(answer_text)
                return cot, answer_text, answer_num
        except json.JSONDecodeError:
            pass

        # Fallback: treat entire content as answer
        answer_num = extract_number(content)
        return content, content, answer_num

    except Exception as e:
        print(f"  Parse error: {e}")
        return None, None, None


def evaluate_dataset(dataset_path: str, output_path: str = None):
    """Evaluate model on AMC23 dataset"""

    # Load dataset
    print(f"Loading dataset from: {dataset_path}")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Total questions: {len(data)}")
    print(f"Model: {MODEL}")
    print("=" * 70)

    results = []
    correct = 0
    total = 0

    for i, item in enumerate(data):
        question_id = item['id']
        question = item['question']
        ground_truth = item['answer']

        print(f"\n[{i+1}/{len(data)}] Question ID: {question_id}")
        print(f"Ground Truth: {ground_truth}")

        # Call API
        response = call_api(question)

        # Parse response
        cot, answer_text, predicted = parse_model_response(response)

        # Check correctness
        is_correct = False
        if predicted is not None and ground_truth is not None:
            # Allow small floating point error
            is_correct = abs(predicted - ground_truth) < 1e-5
            total += 1
            if is_correct:
                correct += 1

        result = {
            'id': question_id,
            'question': question,
            'ground_truth': ground_truth,
            'predicted': predicted,
            'answer_text': answer_text,
            'chain_of_thought': cot,
            'correct': is_correct,
            'raw_response': response
        }
        results.append(result)

        print(f"Predicted: {predicted}")
        print(f"Correct: {'YES' if is_correct else 'NO'}")

        if total > 0:
            print(f"Current Accuracy: {correct}/{total} = {100*correct/total:.2f}%")

        # Save intermediate results
        if output_path and (i + 1) % 5 == 0:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'model': MODEL,
                    'dataset': dataset_path,
                    'total_questions': len(data),
                    'evaluated': i + 1,
                    'correct': correct,
                    'total_valid': total,
                    'accuracy': correct / total if total > 0 else 0,
                    'results': results
                }, f, indent=2, ensure_ascii=False)

        # Rate limiting
        time.sleep(0.5)

    # Final results
    accuracy = correct / total if total > 0 else 0

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"Model: {MODEL}")
    print(f"Dataset: {dataset_path}")
    print(f"Total Questions: {len(data)}")
    print(f"Valid Predictions: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {100*accuracy:.2f}%")
    print("=" * 70)

    # Save final results
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'model': MODEL,
                'dataset': dataset_path,
                'total_questions': len(data),
                'evaluated': len(data),
                'correct': correct,
                'total_valid': total,
                'accuracy': accuracy,
                'results': results
            }, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_path}")

    return accuracy, results


if __name__ == "__main__":
    dataset_path = r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\data\amc23\test.json"
    output_path = r"D:\New_AS_project_latest\SeEv-MCTS-dev\SeEv-MCTS-dev\amc23_cot_results.json"

    evaluate_dataset(dataset_path, output_path)
