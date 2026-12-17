"""Build a human-review CSV from fixed retrieval runs over one corpus."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.evaluation.score_retrieval import read_jsonl


def build_pool(prompts_path, prediction_specs, corpus_path, output_path, k=10):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    prompts = read_jsonl(prompts_path)
    prompt_ids = [row["id"] for row in prompts]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Prompt IDs must be unique")
    catalog = pd.read_parquet(corpus_path)
    catalog["track_id"] = catalog["track_id"].astype(str)
    catalog_by_id = catalog.set_index("track_id", drop=False)
    corpus_ids = set(catalog_by_id.index)

    pool = {prompt_id: defaultdict(set) for prompt_id in prompt_ids}
    for prompt in prompts:
        for track_id in prompt.get("relevant_track_ids", []):
            pool[prompt["id"]][track_id].add("assistant_candidate")

    for model_name, prediction_path in prediction_specs:
        predictions = read_jsonl(prediction_path)
        by_id = {row["id"]: row for row in predictions}
        if len(by_id) != len(predictions):
            raise ValueError(f"Duplicate prediction prompt IDs in {prediction_path}")
        if set(by_id) != set(prompt_ids):
            missing = sorted(set(prompt_ids) - set(by_id))
            extra = sorted(set(by_id) - set(prompt_ids))
            raise ValueError(
                f"Prediction IDs in {prediction_path} must match prompts; "
                f"missing={missing}, extra={extra}"
            )
        for prompt_id, prediction in by_id.items():
            retrieved = prediction.get("retrieved_track_ids")
            if not isinstance(retrieved, list):
                raise ValueError(f"retrieved_track_ids must be a list for {prompt_id}")
            if len(retrieved) != len(set(retrieved)):
                raise ValueError(f"retrieved_track_ids contain duplicates for {prompt_id}")
            outside = set(retrieved[:k]) - corpus_ids
            if outside:
                raise ValueError(
                    f"Track IDs outside retrieval corpus for {prompt_id}: {sorted(outside)}"
                )
            for track_id in retrieved[:k]:
                pool[prompt_id][track_id].add(model_name)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    prior_reviews = {}
    if output.exists():
        with output.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                pair = (row.get("prompt_id", ""), row.get("track_id", ""))
                if pair in prior_reviews:
                    raise ValueError(f"Duplicate prompt-track pair in existing review CSV: {pair}")
                prior_reviews[pair] = row
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "prompt_id", "prompt", "category", "relevance_rule", "track_id",
                "title", "artist", "genres", "pool_sources", "review_decision",
                "reviewer_notes", "secondary_review_decision",
                "secondary_reviewer_notes",
            ]
        )
        prompt_by_id = {row["id"]: row for row in prompts}
        for prompt_id in prompt_ids:
            prompt = prompt_by_id[prompt_id]
            for track_id, sources in sorted(pool[prompt_id].items()):
                if track_id not in catalog_by_id.index:
                    raise ValueError(
                        f"Track ID outside retrieval corpus for {prompt_id}: {track_id}"
                    )
                track = catalog_by_id.loc[track_id]
                genres = track["genres"]
                if hasattr(genres, "tolist"):
                    genres = genres.tolist()
                prior = prior_reviews.get((prompt_id, track_id), {})
                writer.writerow(
                    [
                        prompt_id,
                        prompt["prompt"],
                        prompt["category"],
                        prompt["relevance_rule"],
                        track_id,
                        track["title"],
                        track["artist"],
                        ";".join(genres),
                        ";".join(sorted(sources)),
                        prior.get("review_decision", ""),
                        prior.get("reviewer_notes", ""),
                        prior.get("secondary_review_decision", ""),
                        prior.get("secondary_reviewer_notes", ""),
                    ]
                )
    return sum(len(items) for items in pool.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default="data/evaluation/test_prompts.jsonl")
    parser.add_argument("--corpus", default="data/processed/test.parquet")
    parser.add_argument(
        "--predictions", nargs="+", required=True, metavar="NAME=JSONL",
        help="One fixed ranked-results JSONL per model, e.g. baseline=results/baseline.jsonl",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="data/evaluation/relevance_review.csv")
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    specs = []
    for value in args.predictions:
        if "=" not in value:
            parser.error(f"--predictions expects NAME=JSONL, got {value!r}")
        name, path = value.split("=", 1)
        if not name or not path:
            parser.error(f"--predictions expects NAME=JSONL, got {value!r}")
        specs.append((name, path))
    count = build_pool(args.prompts, specs, args.corpus, args.output, k=args.k)
    print(f"Wrote {count} unique prompt-track pairs to {args.output}")


if __name__ == "__main__":
    main()
