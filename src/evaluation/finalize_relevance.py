"""Apply completed relevance-review decisions to the prompt JSONL."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def finalize_relevance(prompts_path, review_csv_path):
    prompts_path = Path(prompts_path)
    prompts = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prompt_by_id = {row["id"]: row for row in prompts}
    if len(prompt_by_id) != len(prompts):
        raise ValueError("Prompt IDs must be unique")

    reviewed = defaultdict(set)
    seen_pairs = set()
    with Path(review_csv_path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"prompt_id", "track_id", "review_decision"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Review CSV must include prompt_id, track_id, review_decision")
        for row in reader:
            prompt_id, track_id = row["prompt_id"], row["track_id"]
            pair = (prompt_id, track_id)
            if prompt_id not in prompt_by_id:
                raise ValueError(f"Unknown prompt ID in review CSV: {prompt_id}")
            if pair in seen_pairs:
                raise ValueError(f"Duplicate prompt-track pair in review CSV: {pair}")
            seen_pairs.add(pair)
            decision = row["review_decision"].strip().lower()
            if decision not in {"relevant", "not_relevant"}:
                raise ValueError(
                    f"Review decision for {pair} must be relevant or not_relevant"
                )
            secondary = row.get("secondary_review_decision", "").strip().lower()
            if secondary and secondary not in {"relevant", "not_relevant"}:
                raise ValueError(
                    f"Secondary decision for {pair} must be relevant or not_relevant"
                )
            if secondary and secondary != decision:
                raise ValueError(
                    f"Unresolved reviewer disagreement for {pair}; resolve it in the CSV"
                )
            if decision == "relevant":
                reviewed[prompt_id].add(track_id)

    empty = sorted(prompt_id for prompt_id in prompt_by_id if not reviewed[prompt_id])
    if empty:
        raise ValueError("Every prompt needs at least one relevant item: " + ", ".join(empty))
    for prompt_id, prompt in prompt_by_id.items():
        prompt["relevant_track_ids"] = sorted(reviewed[prompt_id])
        prompt["review_status"] = "reviewed"
    prompts_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts),
        encoding="utf-8",
    )
    return len(seen_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default="data/evaluation/test_prompts.jsonl")
    parser.add_argument("--review", default="data/evaluation/relevance_review.csv")
    args = parser.parse_args()
    count = finalize_relevance(args.prompts, args.review)
    print(f"Applied {count} human relevance decisions")


if __name__ == "__main__":
    main()
