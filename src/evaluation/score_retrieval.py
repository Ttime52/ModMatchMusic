"""Score saved ranked-search predictions against the manually judged prompt set."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import retrieval_metrics


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def score_files(
    prompts_path,
    predictions_path,
    k=10,
    corpus_path="data/processed/test.parquet",
):
    prompts = read_jsonl(prompts_path)
    predictions = read_jsonl(predictions_path)
    prompt_by_id = {row["id"]: row for row in prompts}
    if len(prompt_by_id) != len(prompts):
        raise ValueError("Prompt IDs must be unique")
    prediction_by_id = {row["id"]: row for row in predictions}
    if len(prediction_by_id) != len(predictions):
        raise ValueError("Prediction IDs must be unique")
    if set(prediction_by_id) != set(prompt_by_id):
        missing = sorted(set(prompt_by_id) - set(prediction_by_id))
        extra = sorted(set(prediction_by_id) - set(prompt_by_id))
        raise ValueError(f"Prediction IDs must match prompts; missing={missing}, extra={extra}")

    corpus_ids = None
    if corpus_path is not None:
        corpus = pd.read_parquet(corpus_path, columns=["track_id"])
        corpus_ids = set(corpus["track_id"].astype(str))

    cases = []
    unjudged, unreviewed = [], []
    for prompt_id, prompt in prompt_by_id.items():
        relevant = prompt.get("relevant_track_ids", [])
        if not relevant:
            unjudged.append(prompt_id)
            continue
        if prompt.get("review_status") != "reviewed":
            unreviewed.append(prompt_id)
        retrieved = prediction_by_id[prompt_id].get("retrieved_track_ids")
        if not isinstance(retrieved, list):
            raise ValueError(f"retrieved_track_ids must be a list for {prompt_id}")
        if len(retrieved) != len(set(retrieved)):
            raise ValueError(f"retrieved_track_ids contain duplicates for {prompt_id}")
        if len(relevant) != len(set(relevant)):
            raise ValueError(f"relevant_track_ids contain duplicates for {prompt_id}")
        if corpus_ids is not None:
            unknown = (set(retrieved) | set(relevant)) - corpus_ids
            if unknown:
                raise ValueError(
                    f"Track IDs outside retrieval corpus for {prompt_id}: {sorted(unknown)}"
                )
        cases.append({"relevant_ids": relevant, "retrieved_ids": retrieved})
    if unjudged:
        raise ValueError(
            "Cannot score prompts without human relevance IDs: " + ", ".join(unjudged)
        )
    if unreviewed:
        raise ValueError(
            "Cannot score prompts before human review is recorded: " + ", ".join(unreviewed)
        )
    return retrieval_metrics(cases, k=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default="data/evaluation/test_prompts.jsonl")
    parser.add_argument("--predictions", required=True, help="JSONL with id and retrieved_track_ids")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--corpus", default="data/processed/test.parquet",
        help="Parquet retrieval corpus used to validate track IDs",
    )
    parser.add_argument("--output", help="Optional path for the JSON metric report")
    args = parser.parse_args()

    report = score_files(args.prompts, args.predictions, k=args.k, corpus_path=args.corpus)
    rendered = json.dumps(report, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
