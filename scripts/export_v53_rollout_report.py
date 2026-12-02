"""Export per-question, per-rollout terminal answers and rewards from v5.3 traces."""

import argparse
import csv
import json
from pathlib import Path


def load_gold(data_path):
    return {
        str(row["id"]): str(row["answer"])
        for row in (
            json.loads(line)
            for line in data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def export_report(run_dir):
    run_dir = Path(run_dir)
    root = run_dir.parent.parent
    gold = load_gold(root / "data" / "AIME2026" / "aime2026.jsonl")
    records = []
    for trace_path in sorted(
        (run_dir / "trees").glob("*.trace.jsonl"),
        key=lambda path: int(path.name.split(".", 1)[0]),
    ):
        question_id = trace_path.name.split(".", 1)[0]
        rollouts = {}
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            trace = json.loads(line)
            rollout = int(trace["rollout"])
            path = trace.get("path") or []
            if not path:
                raise ValueError(f"rollout {rollout} in {trace_path.name} has no path")
            terminal = path[-1]
            rollouts[str(rollout)] = {
                "rollout": rollout,
                "terminal_node_id": terminal.get("node_id"),
                "generation_source": terminal.get("generation_source"),
                "answer": terminal.get("sub_answer"),
                "reward": terminal.get("reward"),
                "path_node_ids": trace.get("path_node_ids", []),
            }
        missing = [str(number) for number in range(1, 5) if str(number) not in rollouts]
        if missing:
            raise ValueError(f"{trace_path.name} is missing rollouts: {', '.join(missing)}")
        records.append({
            "id": int(question_id),
            "gold": gold.get(question_id),
            "rollouts": [rollouts[str(number)] for number in range(1, 5)],
        })

    records.sort(key=lambda row: row["id"])
    json_path = run_dir / "rollout_terminal_answers_rewards.json"
    json_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_path = run_dir / "rollout_terminal_answers_rewards.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id", "gold", "rollout", "terminal_node_id", "generation_source",
                "reward", "answer", "path_node_ids",
            ],
        )
        writer.writeheader()
        for record in records:
            for rollout in record["rollouts"]:
                writer.writerow({
                    "id": record["id"],
                    "gold": record["gold"],
                    "rollout": rollout["rollout"],
                    "terminal_node_id": rollout["terminal_node_id"],
                    "generation_source": rollout["generation_source"],
                    "reward": rollout["reward"],
                    "answer": rollout["answer"],
                    "path_node_ids": " -> ".join(rollout["path_node_ids"]),
                })
    return json_path, csv_path, len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="newoutputs/aime2026_vpw_v5_3")
    args = parser.parse_args()
    json_path, csv_path, count = export_report(Path(args.run))
    print(f"exported {count} questions")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    main()
