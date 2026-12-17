import csv

import pandas as pd
import pytest

from src.evaluation.metrics import macro_f1, recall_at_k, reciprocal_rank, retrieval_metrics
from src.evaluation.pool_retrieval import build_pool
from src.evaluation.score_retrieval import score_files


def test_recall_at_k_uses_unique_gold_items_and_top_k_only():
    assert recall_at_k(["a", "b", "b"], ["x", "a", "b"], k=2) == pytest.approx(0.5)


def test_reciprocal_rank_returns_first_relevant_rank_or_zero():
    assert reciprocal_rank(["b", "c"], ["x", "b", "c"]) == pytest.approx(0.5)
    assert reciprocal_rank(["b"], ["x", "a"]) == 0.0
    assert reciprocal_rank(["c"], ["x", "b", "c"], k=2) == 0.0


def test_retrieval_metrics_macro_average_prompts():
    cases = [
        {"relevant_ids": ["a"], "retrieved_ids": ["a", "b"]},
        {"relevant_ids": ["c", "d"], "retrieved_ids": ["x", "c"]},
    ]
    assert retrieval_metrics(cases, k=1) == {
        "recall@1": pytest.approx(0.5),
        "precision@1": pytest.approx(0.5),
        "mrr@1": pytest.approx(0.5),
        "prompt_count": 2,
    }


def test_macro_f1_uses_fixed_label_space():
    assert macro_f1(
        y_true=[{"rock"}, {"pop"}],
        y_pred=[{"rock"}, {"rock"}],
        labels=["rock", "pop"],
    ) == pytest.approx(1 / 3)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_recall_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="k"):
        recall_at_k(["a"], ["a"], k=k)


def test_metrics_reject_missing_gold_and_empty_case_set():
    with pytest.raises(ValueError, match="relevant_ids"):
        reciprocal_rank([], ["a"])
    with pytest.raises(ValueError, match="at least one prompt"):
        retrieval_metrics([])


def test_macro_f1_rejects_unknown_labels_and_mismatched_rows():
    with pytest.raises(ValueError, match="outside"):
        macro_f1([{"rock"}], [{"jazz"}], labels=["rock", "pop"])
    with pytest.raises(ValueError, match="same nonzero"):
        macro_f1([{"rock"}], [], labels=["rock"])


def test_score_files_requires_gold_ids_and_matching_prediction_ids(tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    prompts.write_text(
        '{"id":"p1","relevant_track_ids":["a"],"review_status":"reviewed"}\n'
        '{"id":"p2","relevant_track_ids":[],"review_status":"pending_human_review"}\n',
        encoding="utf-8",
    )
    predictions.write_text(
        '{"id":"p1","retrieved_track_ids":["a"]}\n'
        '{"id":"p2","retrieved_track_ids":["b"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="without human relevance IDs: p2"):
        score_files(prompts, predictions, corpus_path=None)


def test_score_files_computes_metrics_for_complete_fixture(tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    prompts.write_text(
        '{"id":"p1","relevant_track_ids":["a"],"review_status":"reviewed"}\n'
        '{"id":"p2","relevant_track_ids":["b"],"review_status":"reviewed"}\n',
        encoding="utf-8",
    )
    predictions.write_text(
        '{"id":"p1","retrieved_track_ids":["a"]}\n'
        '{"id":"p2","retrieved_track_ids":["x","b"]}\n',
        encoding="utf-8",
    )
    assert score_files(prompts, predictions, k=10, corpus_path=None) == {
        "recall@10": pytest.approx(1.0),
        "precision@10": pytest.approx(0.1),
        "mrr@10": pytest.approx(0.75),
        "prompt_count": 2,
    }


def test_score_files_blocks_pending_human_review(tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    prompts.write_text(
        '{"id":"p1","relevant_track_ids":["a"],"review_status":"pending_human_review"}\n',
        encoding="utf-8",
    )
    predictions.write_text(
        '{"id":"p1","retrieved_track_ids":["a"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="before human review"):
        score_files(prompts, predictions, corpus_path=None)


def test_build_pool_merges_rankings_and_writes_corpus_metadata(tmp_path, monkeypatch):
    prompts = tmp_path / "prompts.jsonl"
    baseline = tmp_path / "baseline.jsonl"
    finetuned = tmp_path / "finetuned.jsonl"
    followup = tmp_path / "followup.jsonl"
    output = tmp_path / "review.csv"
    prompts.write_text(
        '{"id":"p1","prompt":"happy","category":"direct_mood",'
        '"relevance_rule":"positive lyrics", "relevant_track_ids":["seed"]}\n',
        encoding="utf-8",
    )
    baseline.write_text(
        '{"id":"p1","retrieved_track_ids":["a","b"]}\n', encoding="utf-8"
    )
    finetuned.write_text(
        '{"id":"p1","retrieved_track_ids":["b","c"]}\n', encoding="utf-8"
    )
    followup.write_text(
        '{"id":"p1","retrieved_track_ids":["b","d"]}\n', encoding="utf-8"
    )
    catalog = pd.DataFrame(
        [
            {"track_id": "seed", "title": "Seed Song", "artist": "A", "genres": ["pop"]},
            {"track_id": "a", "title": "Song A", "artist": "B", "genres": ["rock"]},
            {"track_id": "b", "title": "Song B", "artist": "C", "genres": ["r&b"]},
            {"track_id": "c", "title": "Song C", "artist": "D", "genres": ["hip-hop"]},
            {"track_id": "d", "title": "Song D", "artist": "E", "genres": ["pop"]},
        ]
    )
    monkeypatch.setattr("src.evaluation.pool_retrieval.pd.read_parquet", lambda *_args, **_kwargs: catalog)

    count = build_pool(
        prompts,
        [("baseline", baseline), ("finetuned", finetuned)],
        "synthetic.parquet",
        output,
        k=2,
    )

    assert count == 4
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows_by_id = {row["track_id"]: row for row in rows}
    assert rows_by_id["seed"]["pool_sources"] == "assistant_candidate"
    assert rows_by_id["b"]["pool_sources"] == "baseline;finetuned"
    assert rows_by_id["c"]["title"] == "Song C"
    assert rows_by_id["c"]["genres"] == "hip-hop"

    rows_by_id["a"]["review_decision"] = "relevant"
    rows_by_id["a"]["reviewer_notes"] = "reviewed before adding another model"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    updated_count = build_pool(
        prompts,
        [("baseline", baseline), ("finetuned", finetuned), ("followup", followup)],
        "synthetic.parquet",
        output,
        k=2,
    )
    assert updated_count == 5
    with output.open(encoding="utf-8", newline="") as stream:
        updated = {row["track_id"]: row for row in csv.DictReader(stream)}
    assert updated["a"]["review_decision"] == "relevant"
    assert updated["a"]["reviewer_notes"] == "reviewed before adding another model"
    assert updated["d"]["pool_sources"] == "followup"
