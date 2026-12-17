"""Create ranked prompt-to-track predictions for the held-out retrieval corpus."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.evaluation.score_retrieval import read_jsonl


def predict(prompts_path, corpus_path, encoder_name, output_path, k=10, batch_size=64):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    prompts = read_jsonl(prompts_path)
    prompt_ids = [row["id"] for row in prompts]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("Prompt IDs must be unique")
    corpus = pd.read_parquet(corpus_path, columns=["track_id", "lyrics_text"])
    corpus["track_id"] = corpus["track_id"].astype(str)
    if corpus["track_id"].duplicated().any():
        raise ValueError("Corpus track IDs must be unique")
    if corpus["lyrics_text"].isna().any():
        raise ValueError("Corpus lyrics_text cannot contain missing values")

    encoder = SentenceTransformer(encoder_name)
    query_vectors = encoder.encode(
        [row["prompt"] for row in prompts],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    track_vectors = encoder.encode(
        corpus["lyrics_text"].astype(str).tolist(),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    similarities = np.asarray(query_vectors) @ np.asarray(track_vectors).T

    predictions = []
    track_ids = corpus["track_id"].tolist()
    for prompt, scores in zip(prompts, similarities):
        # Stable tie-breaking makes repeated runs deterministic.
        order = np.lexsort((np.asarray(track_ids), -scores))[: min(k, len(track_ids))]
        predictions.append(
            {"id": prompt["id"], "retrieved_track_ids": [track_ids[i] for i in order]}
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
        encoding="utf-8",
    )
    return len(predictions), min(k, len(track_ids))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", default="data/evaluation/test_prompts.jsonl")
    parser.add_argument("--corpus", default="data/processed/test.parquet")
    parser.add_argument(
        "--encoder", default="sentence-transformers/all-MiniLM-L6-v2",
        help="Hugging Face model ID or local SentenceTransformer checkpoint",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.k < 1 or args.batch_size < 1:
        parser.error("--k and --batch-size must be positive")
    prompt_count, result_count = predict(
        args.prompts,
        args.corpus,
        args.encoder,
        args.output,
        k=args.k,
        batch_size=args.batch_size,
    )
    print(f"Wrote top-{result_count} predictions for {prompt_count} prompts to {args.output}")


if __name__ == "__main__":
    main()
