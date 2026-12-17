import numpy as np
import pandas as pd
import pytest

from src.models.baseline import BaselineSearch


class StubEncoder:
    def encode(self, texts, convert_to_numpy=True):
        vectors = {"bright": [1, 0], "soft": [0.8, 0.6], "dark": [0, 1]}
        return np.asarray([vectors[text] for text in texts], dtype="float32")


@pytest.fixture
def songs():
    return pd.DataFrame([
        {"track_id": "a", "title": "A", "artist": "One", "genres": ["pop"], "lyrics_text": "bright"},
        {"track_id": "b", "title": "B", "artist": "Two", "genres": ["Rock", "Pop"], "lyrics_text": "soft"},
        {"track_id": "c", "title": "C", "artist": "Three", "genres": ["rock"], "lyrics_text": "dark"},
        {"track_id": "d", "title": "D", "artist": "Four", "genres": ["rock"], "lyrics_text": None},
    ])


@pytest.fixture
def searcher(songs):
    return BaselineSearch.from_dataframe(songs, StubEncoder(), "stub", batch_size=2)


def test_order_count_and_no_lyrics(searcher):
    found = searcher.search("bright", k=3)
    assert [item["track_id"] for item in found] == ["a", "b", "c"]
    assert all("lyrics_text" not in item for item in found)
    assert found[0]["score"] >= found[1]["score"] >= found[2]["score"]


def test_genre_filter_and_short_result(searcher):
    found = searcher.search("bright", genre=" ROCK ", k=10)
    assert [item["track_id"] for item in found] == ["b", "c"]
    assert all("rock" in item["genres"] for item in found)
    assert searcher.search("bright", genre="unknown") == []


@pytest.mark.parametrize("prompt", ["", "  ", None, 123])
def test_invalid_prompt(searcher, prompt):
    with pytest.raises(ValueError, match="prompt"):
        searcher.search(prompt)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(searcher, k):
    with pytest.raises(ValueError, match="k"):
        searcher.search("bright", k=k)


def test_saved_index_and_metadata_alignment(searcher, songs, tmp_path):
    searcher.save(tmp_path)
    loaded = BaselineSearch.load(tmp_path, StubEncoder(), "stub", songs)
    assert loaded.search("bright", genre="rock", k=2) == searcher.search("bright", genre="rock", k=2)
    with pytest.raises(ValueError, match="different encoder"):
        BaselineSearch.load(tmp_path, StubEncoder(), "other", songs)
    assert loaded.index.ntotal == len(loaded.metadata) == 3


@pytest.mark.parametrize("column,value", [
    ("lyrics_text", "dark"),
    ("genres", ["country"]),
])
def test_load_rejects_changed_source_with_same_track_id(searcher, songs, tmp_path, column, value):
    searcher.save(tmp_path)
    changed = songs.copy(deep=True)
    changed.at[0, column] = value
    assert changed["track_id"].tolist() == songs["track_id"].tolist()
    with pytest.raises(ValueError, match="stale"):
        BaselineSearch.load(tmp_path, StubEncoder(), "stub", changed)


def test_load_rejects_legacy_manifest_without_fingerprint(searcher, songs, tmp_path):
    import json

    searcher.save(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "bright" not in manifest_path.read_text(encoding="utf-8")
    del manifest["source_sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        BaselineSearch.load(tmp_path, StubEncoder(), "stub", songs)
