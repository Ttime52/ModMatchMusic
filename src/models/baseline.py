"""Pretrained, cosine-similarity song retrieval. No encoder training occurs here."""

import hashlib
import json
import platform
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


FIELDS = ("track_id", "title", "artist", "genres")


def normalize_genres(value):
    """Accept the cleaner's lists and JSON-serialized lists, never split labels on '-' or '&'."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            value = parsed if isinstance(parsed, list) else [value]
        except json.JSONDecodeError:
            value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return sorted({str(item).strip().casefold() for item in value if isinstance(item, str) and item.strip()})


def catalog_fingerprint(songs):
    """Hash the ordered source catalog without storing lyrics in the manifest."""
    required = set(FIELDS) | {"lyrics_text"}
    missing = required - set(songs.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    digest = hashlib.sha256()
    for track_id, title, artist, genres, lyrics in songs[list(FIELDS) + ["lyrics_text"]].itertuples(index=False, name=None):
        record = [
            str(track_id), str(title), str(artist), normalize_genres(genres),
            lyrics if isinstance(lyrics, str) else None,
        ]
        digest.update(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_encoder(model_name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class BaselineSearch:
    def __init__(self, encoder, model_name, metadata, index, source_fingerprint):
        if index.ntotal != len(metadata):
            raise ValueError("FAISS index and metadata row counts differ")
        self.encoder = encoder
        self.model_name = model_name
        self.metadata = metadata.reset_index(drop=True)
        self.index = index
        self.source_fingerprint = source_fingerprint
        self.genre_rows = {}
        for row, labels in enumerate(self.metadata["genres"]):
            for label in labels:
                self.genre_rows.setdefault(label, []).append(row)
        # Exact per-genre indices avoid scanning unrelated global hits.
        self.genre_indices = {}
        for label, rows in self.genre_rows.items():
            subset = faiss.IndexFlatIP(index.d)
            vectors = np.vstack([index.reconstruct(int(row)) for row in rows]).astype("float32")
            subset.add(vectors)
            self.genre_indices[label] = subset

    @classmethod
    def from_dataframe(cls, songs, encoder, model_name, batch_size=64):
        source_fingerprint = catalog_fingerprint(songs)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        lyrics = songs["lyrics_text"]
        valid = lyrics.map(lambda value: isinstance(value, str) and bool(value.strip()))
        catalog = songs.loc[valid, list(FIELDS) + ["lyrics_text"]].reset_index(drop=True)
        if catalog.empty:
            raise ValueError("No valid lyrics to index")
        if catalog["track_id"].isna().any() or not catalog["track_id"].is_unique:
            raise ValueError("track_id must be present and unique")
        metadata = catalog[list(FIELDS)].copy()
        metadata["genres"] = metadata["genres"].map(normalize_genres)
        chunks = []
        for start in range(0, len(catalog), batch_size):
            batch = catalog["lyrics_text"].iloc[start:start + batch_size].tolist()
            chunks.append(np.asarray(encoder.encode(batch, convert_to_numpy=True), dtype="float32"))
        vectors = np.ascontiguousarray(np.vstack(chunks), dtype="float32")
        if vectors.ndim != 2 or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Encoder returned invalid embeddings")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(encoder, model_name, metadata, index, source_fingerprint)

    def search(self, prompt: str, genre: str | None = None, k: int = 10):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be nonempty text")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if genre is not None:
            if not isinstance(genre, str) or not genre.strip():
                raise ValueError("genre must be nonempty text")
            label = genre.strip().casefold()
            if label not in self.genre_indices:
                return []
            index, rows = self.genre_indices[label], self.genre_rows[label]
        else:
            index, rows = self.index, None
        query = np.asarray(self.encoder.encode([prompt.strip()], convert_to_numpy=True), dtype="float32")
        if query.shape != (1, index.d) or not np.isfinite(query).all() or np.linalg.norm(query) == 0:
            raise ValueError("Encoder returned an invalid query embedding")
        query = np.ascontiguousarray(query)
        faiss.normalize_L2(query)
        scores, positions = index.search(query, min(k, index.ntotal))
        result = []
        for score, position in zip(scores[0], positions[0]):
            row = int(position)
            if rows is not None:
                row = rows[row]
            item = self.metadata.iloc[row]
            result.append({**{field: item[field] for field in FIELDS}, "score": float(score)})
        return result

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "songs.faiss"))
        self.metadata.to_parquet(directory / "metadata.parquet", index=False)
        digest = hashlib.sha256("\n".join(map(str, self.metadata["track_id"])).encode()).hexdigest()
        (directory / "manifest.json").write_text(json.dumps({"model_name": self.model_name, "count": len(self.metadata), "dimension": self.index.d, "track_ids_sha256": digest, "source_sha256": self.source_fingerprint}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory, encoder, model_name, songs):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest["model_name"] != model_name:
            raise ValueError("Saved index uses a different encoder")
        if manifest.get("source_sha256") != catalog_fingerprint(songs):
            raise ValueError("Saved index is stale or lacks a source fingerprint; rebuild it")
        metadata = pd.read_parquet(directory / "metadata.parquet")
        metadata["genres"] = metadata["genres"].map(normalize_genres)
        digest = hashlib.sha256("\n".join(map(str, metadata["track_id"])).encode()).hexdigest()
        index = faiss.read_index(str(directory / "songs.faiss"))
        if digest != manifest["track_ids_sha256"] or len(metadata) != manifest["count"] or index.d != manifest["dimension"]:
            raise ValueError("Saved index metadata failed validation")
        return cls(encoder, model_name, metadata, index, manifest["source_sha256"])


def benchmark(searcher, prompts, genre, k=50, repeats=20):
    """Warm up, then time complete prompt encoding and retrieval calls."""
    if not prompts or repeats < 1:
        raise ValueError("prompts and repeats must be nonempty")
    searcher.search(prompts[0], genre=genre, k=k)
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        searcher.search(prompts[i % len(prompts)], genre=genre, k=k)
        times.append((time.perf_counter() - start) * 1000)
    return {"mean_latency_ms": float(np.mean(times)), "p95_latency_ms": float(np.percentile(times, 95)), "repeats": repeats, "hardware": platform.platform() + "; " + platform.processor(), "python": platform.python_version()}
