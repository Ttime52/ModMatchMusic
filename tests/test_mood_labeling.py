import importlib
import json

import pandas as pd
import pytest

from src.data.label_moods import (
    CHECKPOINT_FIELDS, combine_shards, dataset_fingerprint, label_songs, parse_response, read_csv,
    review_metrics, sample_review, two_shard_ids, validate_coverage,
    write_csv_atomic, write_shard_manifests,
)


TAXONOMY = {"sad": "Sadness", "happy": "Joy", "calm": "Peace", "energetic": "Excitement", "romantic": "Love", "angry": "Anger", "nostalgic": "Memories", "hopeful": "Optimism"}


def test_parse_valid_multilabel_and_reject_bad_responses():
    assert parse_response('{"moods":["sad","nostalgic"],"needs_review":false}', TAXONOMY)["moods"] == ["sad", "nostalgic"]
    for raw in ('garbage', '{"moods":["unknown"],"needs_review":false}', '{"moods":["sad","sad"],"needs_review":false}', '{"moods":[],"needs_review":false}', '{"moods":["sad"],"needs_review":"false"}'):
        with pytest.raises(ValueError):
            parse_response(raw, TAXONOMY)


def test_coverage_rejects_duplicates_missing_and_nontraining():
    valid = [{"track_id": "a", "moods": '["sad"]', "needs_review": "false"}, {"track_id": "b", "moods": '["happy"]', "needs_review": "false"}]
    assert validate_coverage(valid, {"a", "b"}, TAXONOMY)
    for rows in (valid[:1], valid + [valid[0]], valid + [{"track_id": "test", "moods": '["sad"]'}]):
        with pytest.raises(ValueError):
            validate_coverage(rows, {"a", "b"}, TAXONOMY)
    with pytest.raises(ValueError):
        validate_coverage([dict(valid[0], moods="[]"), valid[1]], {"a", "b"}, TAXONOMY)


def test_retry_checkpoint_resume_and_no_lyrics(tmp_path):
    songs = pd.DataFrame([{"track_id": "a", "lyrics_text": "I miss the past"}, {"track_id": "b", "lyrics_text": "A new day"}])
    assignments = [{"track_id": key, "split": "train"} for key in ("a", "b")]
    checkpoint, final = tmp_path / "checkpoint.csv", tmp_path / "final.csv"
    calls = []

    def generate(prompt, model):
        calls.append(prompt)
        if len(calls) == 1:
            return "invalid"
        if "new day" in prompt:
            return '{"moods":[],"needs_review":true}'
        return '{"moods":["sad","nostalgic"],"needs_review":false}'

    records = label_songs(songs, assignments, TAXONOMY, "{taxonomy}\n{lyrics}", generate, "local-test", "v1", checkpoint, final, batch_size=1, retries=1)
    assert records["a"]["status"] == "labeled"
    assert records["b"]["status"] == "review"
    assert not final.exists()
    assert "I miss the past" not in checkpoint.read_text(encoding="utf-8")
    first_calls = len(calls)

    def resolved(prompt, model):
        calls.append(prompt)
        return '{"moods":["hopeful"],"needs_review":false}'

    label_songs(songs, assignments, TAXONOMY, "{taxonomy}\n{lyrics}", resolved, "local-test", "v1", checkpoint, final)
    assert len(calls) == first_calls + 1
    assert len(read_csv(final)) == 2
    assert "new day" not in final.read_text(encoding="utf-8")


def test_sampling_and_review_metrics(tmp_path):
    assignments = [{"track_id": str(i), "split": "train"} for i in range(160)] + [{"track_id": "test", "split": "test"}]
    one = sample_review(assignments, {}, tmp_path / "review.csv", seed=42)
    two = sample_review(assignments, {}, tmp_path / "review.csv", seed=42)
    assert [row["track_id"] for row in one] == [row["track_id"] for row in two]
    assert len(one) == 150 and "test" not in {row["track_id"] for row in one}
    assert review_metrics(one)["acceptance_rate"] is None
    for row in one:
        row["predicted_moods"] = '["sad"]'
        row["human_moods"] = '["sad"]'
        row["is_reasonable"] = "true"
    one[0]["is_reasonable"] = "false"
    assert review_metrics(one) == {"completed": 150, "reasonable": 149, "unreasonable": 1, "acceptance_rate": 149 / 150 * 100}


def test_import_has_no_side_effects(monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", lambda *args, **kwargs: pytest.fail("read on import"))
    importlib.reload(importlib.import_module("src.data.label_moods"))


def test_two_shards_and_merge(tmp_path):
    assignments = [{"track_id": f"{i:04d}", "split": "train"} for i in range(4000)]
    assignments.append({"track_id": "test", "split": "test"})
    left, right = two_shard_ids(assignments)
    assert len(left) == len(right) == 2000
    assert left.isdisjoint(right) and "test" not in left | right
    paths = write_shard_manifests(assignments, tmp_path)
    assert len(read_csv(paths[0])) == len(read_csv(paths[1])) == 2000
    checkpoints = [tmp_path / "left.csv", tmp_path / "right.csv"]
    for path, ids in zip(checkpoints, (left, right)):
        write_csv_atomic(path, CHECKPOINT_FIELDS, [
            {"track_id": item, "moods": '["sad"]', "needs_review": "false",
             "status": "labeled", "model": "local-test", "prompt_version": "v1",
             "config_sha256": "same"} for item in sorted(ids)
        ])
    output = tmp_path / "merged.csv"
    merged = combine_shards(assignments, checkpoints, TAXONOMY, output)
    assert len(merged) == len(read_csv(output)) == 4000
    assert "lyrics_text" not in output.read_text(encoding="utf-8")
    wrong = read_csv(checkpoints[1])
    wrong[0]["track_id"] = "0000"
    write_csv_atomic(checkpoints[1], CHECKPOINT_FIELDS, wrong)
    with pytest.raises(ValueError, match="out-of-shard"):
        combine_shards(assignments, checkpoints, TAXONOMY, output)


def test_dataset_fingerprint_checks_lyrics_without_outputting_them():
    songs = pd.DataFrame([{"track_id": "b", "lyrics_text": "secret lyric"}, {"track_id": "a", "lyrics_text": "another lyric"}])
    fingerprint = dataset_fingerprint(songs)
    assert fingerprint == dataset_fingerprint(songs.iloc[::-1])
    assert "secret" not in fingerprint and len(fingerprint) == 64
    changed = songs.copy()
    changed.loc[0, "lyrics_text"] = "different lyric"
    assert fingerprint != dataset_fingerprint(changed)
