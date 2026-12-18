"""Local, resumable lyric mood annotation. No I/O occurs on import."""

import argparse
import csv
import hashlib
import json
import os
import random
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from src.utils.config import load_config


CHECKPOINT_FIELDS = ("track_id", "moods", "needs_review", "status", "model", "prompt_version", "config_sha256")
REVIEW_FIELDS = ("track_id", "predicted_moods", "human_moods", "is_reasonable", "review_notes", "config_sha256")


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv_atomic(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def taxonomy_labels(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = data["labels"]
    if len(labels) != 8 or any(not isinstance(value, str) or not value for value in labels.values()):
        raise ValueError("Taxonomy must contain exactly eight defined moods")
    return labels


def parse_response(raw, allowed):
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Malformed model JSON") from exc
    if not isinstance(value, dict) or set(value) != {"moods", "needs_review"}:
        raise ValueError("Model response must contain moods and needs_review only")
    moods = value["moods"]
    if not isinstance(moods, list) or len(moods) > 3 or len(moods) != len(set(map(str, moods))):
        raise ValueError("Expected zero to three distinct moods")
    if any(not isinstance(mood, str) or mood not in allowed for mood in moods):
        raise ValueError("Unknown mood")
    if type(value["needs_review"]) is not bool:
        raise ValueError("needs_review must be boolean")
    if not moods and not value["needs_review"]:
        raise ValueError("Empty moods require review")
    return value


def load_training(train_path, assignments_path):
    assignments = read_csv(assignments_path)
    if not assignments or any(not row.get("track_id") or row.get("split") not in {"train", "validation", "test"} for row in assignments):
        raise ValueError("Invalid or missing split assignments")
    ids = [row["track_id"] for row in assignments]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate split track IDs")
    train_ids = {row["track_id"] for row in assignments if row["split"] == "train"}
    songs = pd.read_parquet(train_path, columns=["track_id", "lyrics_text"])
    if songs["track_id"].isna().any() or songs["track_id"].duplicated().any():
        raise ValueError("Missing or duplicate training track IDs")
    if set(songs["track_id"].astype(str)) != train_ids:
        raise ValueError("Training Parquet and split assignments disagree")
    return songs.sort_values("track_id")


def two_shard_ids(assignments):
    """Stable, disjoint halves of the original train split."""
    ids = sorted(row["track_id"] for row in assignments if row["split"] == "train")
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Training IDs must be present and unique")
    midpoint = (len(ids) + 1) // 2
    return set(ids[:midpoint]), set(ids[midpoint:])


def dataset_fingerprint(songs):
    """Hash IDs and exact lyric text without exposing the lyrics."""
    if songs["track_id"].isna().any() or songs["track_id"].duplicated().any():
        raise ValueError("Missing or duplicate track IDs")
    digest = hashlib.sha256()
    for track_id, lyrics in songs[["track_id", "lyrics_text"]].sort_values("track_id").itertuples(index=False, name=None):
        if not isinstance(lyrics, str):
            raise ValueError("Missing lyrics")
        for value in (str(track_id), lyrics):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def write_shard_manifests(assignments, directory):
    halves = two_shard_ids(assignments)
    paths = []
    for index, ids in enumerate(halves):
        path = Path(directory) / f"mood_track_ids_{index}_of_2.csv"
        write_csv_atomic(path, ("track_id",), [{"track_id": item} for item in sorted(ids)])
        paths.append(path)
    return paths


def combine_shards(assignments, checkpoint_paths, allowed, output):
    halves = two_shard_ids(assignments)
    combined = {}
    fingerprints = set()
    for index, path in enumerate(checkpoint_paths):
        rows = read_csv(path)
        ids = [row.get("track_id") for row in rows]
        if len(ids) != len(set(ids)) or any(item not in halves[index] for item in ids):
            raise ValueError(f"Shard {index} has duplicate or out-of-shard IDs")
        for row in rows:
            if row.get("status") not in {"labeled", "review"}:
                raise ValueError("Invalid checkpoint status")
            fingerprints.add(row.get("config_sha256"))
            combined[row["track_id"]] = row
    if len(fingerprints) > 1:
        raise ValueError("Shards used different labeling configurations")
    all_ids = halves[0] | halves[1]
    final = [combined[key] for key in sorted(combined) if combined[key]["status"] == "labeled"]
    if len(final) == len(all_ids):
        validate_coverage(final, all_ids, allowed)
        write_csv_atomic(output, CHECKPOINT_FIELDS, final)
    elif Path(output).exists():
        Path(output).unlink()
    return combined


def validate_coverage(rows, train_ids, allowed):
    ids = [row.get("track_id") for row in rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate annotation track IDs")
    if set(ids) != set(train_ids):
        raise ValueError("Missing training IDs or non-training IDs in annotations")
    for row in rows:
        parsed = json.loads(row["moods"])
        if not isinstance(parsed, list) or not 1 <= len(parsed) <= 3 or len(parsed) != len(set(parsed)) or any(mood not in allowed for mood in parsed):
            raise ValueError("Invalid or empty final moods")
        if row.get("needs_review") == "true":
            raise ValueError("Unresolved review flag in final labels")
    return True


def ollama_generate(prompt, model, endpoint="http://127.0.0.1:11434/api/generate"):
    if not endpoint.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("Only a local Ollama endpoint is allowed")
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0}}).encode("utf-8")
    request = urllib.request.Request(endpoint, payload, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["response"]


def label_songs(songs, assignments, taxonomy, template, generate, model, prompt_version, checkpoint, output, batch_size=25, retries=2, max_chars=12000):
    if batch_size < 1 or retries < 0 or max_chars < 1:
        raise ValueError("Invalid batch size, retry count, or lyric limit")
    allowed = set(taxonomy)
    train_ids = {row["track_id"] for row in assignments if row["split"] == "train"}
    if set(songs["track_id"].astype(str)) != train_ids or not songs["track_id"].is_unique:
        raise ValueError("Training songs do not match split assignments")
    settings = {"model": model, "prompt_version": prompt_version, "taxonomy": taxonomy, "template": template, "max_chars": max_chars, "temperature": 0}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    existing = read_csv(checkpoint)
    if len(existing) != len({row["track_id"] for row in existing}) or any(row["track_id"] not in train_ids for row in existing):
        raise ValueError("Checkpoint contains duplicate or non-training IDs")
    if any(row.get("config_sha256") != fingerprint for row in existing):
        raise ValueError("Checkpoint configuration changed; choose a new checkpoint path")
    for row in existing:
        if row.get("status") == "labeled":
            parsed = parse_response(json.dumps({"moods": json.loads(row["moods"]), "needs_review": row.get("needs_review") == "true"}), allowed)
            if not parsed["moods"] or parsed["needs_review"]:
                raise ValueError("Invalid successful checkpoint record")
    records = {row["track_id"]: row for row in existing}
    pending = [(str(row.track_id), row.lyrics_text) for row in songs.itertuples(index=False) if records.get(str(row.track_id), {}).get("status") != "labeled"]
    for start in range(0, len(pending), batch_size):
        for track_id, lyrics in pending[start:start + batch_size]:
            result = None
            if isinstance(lyrics, str) and lyrics.strip():
                prompt = template.format(taxonomy="\n".join(f"- {key}: {value}" for key, value in taxonomy.items()), lyrics=lyrics[:max_chars])
                for _ in range(retries + 1):
                    try:
                        result = parse_response(generate(prompt, model), allowed)
                        break
                    except (ValueError, KeyError, OSError, TimeoutError):
                        pass
            moods = result["moods"] if result else []
            needs_review = result["needs_review"] if result else True
            # Truncated lyrics or an uncertain model decision cannot be final labels.
            if isinstance(lyrics, str) and len(lyrics) > max_chars:
                needs_review = True
            records[track_id] = {"track_id": track_id, "moods": json.dumps(moods), "needs_review": str(needs_review).lower(), "status": "review" if needs_review else "labeled", "model": model, "prompt_version": prompt_version, "config_sha256": fingerprint}
        write_csv_atomic(checkpoint, CHECKPOINT_FIELDS, [records[key] for key in sorted(records)])
    final = [records[key] for key in sorted(records) if records[key]["status"] == "labeled"]
    if len(final) == len(train_ids):
        validate_coverage(final, train_ids, allowed)
        write_csv_atomic(output, CHECKPOINT_FIELDS, final)
    elif Path(output).exists():
        Path(output).unlink()
    return records


def sample_review(assignments, records, path, seed=42, size=150):
    train_ids = sorted(row["track_id"] for row in assignments if row["split"] == "train")
    if len(train_ids) < size:
        raise ValueError("Fewer training songs than requested review sample")
    chosen = random.Random(seed).sample(train_ids, size)
    prior = {row["track_id"]: row for row in read_csv(path)}
    if prior and set(prior) != set(chosen):
        raise ValueError("Existing review sample differs; preserve completed reviews")
    rows = []
    for track_id in chosen:
        old = prior.get(track_id, {})
        prediction = records.get(track_id, {}).get("moods", "")
        fingerprint = records.get(track_id, {}).get("config_sha256", "")
        if old.get("is_reasonable", "").strip() and (old.get("predicted_moods", "") != prediction or old.get("config_sha256", "") != fingerprint):
            raise ValueError("Reviewed prediction changed; use an independent sample for new evaluation")
        rows.append({"track_id": track_id, "predicted_moods": prediction, "human_moods": old.get("human_moods", ""), "is_reasonable": old.get("is_reasonable", ""), "review_notes": old.get("review_notes", ""), "config_sha256": fingerprint})
    write_csv_atomic(path, REVIEW_FIELDS, rows)
    return rows


def review_metrics(rows, sample_size=150):
    if len(rows) != sample_size or len({row["track_id"] for row in rows}) != sample_size:
        raise ValueError("Review file must contain the full unique sample")
    completed = []
    for row in rows:
        if row.get("is_reasonable", "").strip().lower() not in {"true", "false"}:
            continue
        try:
            predicted = json.loads(row.get("predicted_moods", ""))
            human = json.loads(row.get("human_moods", ""))
        except ValueError:
            continue
        if isinstance(predicted, list) and predicted and isinstance(human, list) and all(isinstance(mood, str) for mood in human):
            completed.append(row)
    reasonable = sum(row["is_reasonable"].strip().lower() == "true" for row in completed)
    return {"completed": len(completed), "reasonable": reasonable, "unreasonable": len(completed) - reasonable, "acceptance_rate": reasonable / sample_size * 100 if len(completed) == sample_size else None}


def write_report(path, train_count, records, review_rows, model, prompt_version):
    labeled = [row for row in records.values() if row["status"] == "labeled"]
    distribution = Counter(mood for row in labeled for mood in json.loads(row["moods"]))
    multiple = sum(len(json.loads(row["moods"])) > 1 for row in labeled)
    metrics = review_metrics(review_rows) if review_rows else {"completed": 0, "reasonable": 0, "unreasonable": 0, "acceptance_rate": None}
    rate = metrics["acceptance_rate"]
    problem_counts = Counter()
    for row in review_rows:
        if row.get("is_reasonable", "").strip().lower() == "false":
            try:
                problem_counts.update(json.loads(row.get("predicted_moods") or "[]"))
            except ValueError:
                pass
    lines = [
        "# Mood label quality", "", f"- Training songs: {train_count}",
        f"- Successfully labeled: {len(labeled)}", f"- Unresolved: {train_count - len(labeled)}",
        f"- Songs with multiple moods: {multiple}", f"- Model: {model or 'not run'}",
        f"- Prompt version: {prompt_version}", "", "## Mood distribution", "",
        *[f"- {mood}: {distribution[mood]}" for mood in taxonomy_labels("configs/mood_labels.json")],
        "", "## Human review", "", f"- Sample size: {len(review_rows)}",
        f"- Completed reviews: {metrics['completed']}", f"- Reasonable: {metrics['reasonable']}",
        f"- Unreasonable: {metrics['unreasonable']}",
        f"- Acceptance rate: {rate:.1f}%" if rate is not None else "- Acceptance rate: incomplete (fewer than 150 completed reviews)",
        f"- 80% target: {'PASS' if rate is not None and rate >= 80 else 'FAIL' if rate is not None else 'NOT VERIFIED'}",
        "", "## Common annotation errors", "",
    ]
    lines.append("Review notes require manual synthesis; private notes are excluded from this report to avoid copying lyrics.")
    lines.extend(["", "## Problematic predicted categories", ""])
    lines.extend(f"- {mood}: {count} unreasonable reviews" for mood, count in problem_counts.most_common()) if problem_counts else lines.append("Not assessed until human review is complete.")
    lines.extend(["", "## Limitations and potential biases", "", "LLM generated labels may contain biases and inaccuracies. Mood labels are subjective. Lyrics alone may not reflect musical mood. Genres are not reliable mood labels. Human reviewed test data is more reliable for final evaluation than automatically generated training labels. Generated moods are not verified ground truth.", ""])
    if rate is not None and rate < 80:
        lines.extend(["", "## Recommended adjustment", "", "Inspect the disagreement notes and problematic categories, then refine the taxonomy or prompt. Use a fresh independent sample for final evaluation."])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["label", "sample", "report", "validate", "shards", "merge", "fingerprint"])
    parser.add_argument("--model", default="", help="Installed local Ollama model, required for label")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--shard", type=int, choices=[0, 1], help="Label one of two sorted training halves")
    args = parser.parse_args()
    cfg = load_config()
    processed = Path(cfg["paths"]["processed"])
    assignments = read_csv(processed / "split_assignments.csv")
    train_ids = {row["track_id"] for row in assignments if row.get("split") == "train"}
    if not train_ids or len(assignments) != len({row.get("track_id") for row in assignments}):
        raise ValueError("Missing or duplicate split assignments")
    annotations = Path("data/annotations")
    checkpoint, output, review = (annotations / name for name in ("mood_checkpoint.csv", "train_mood_labels.csv", "mood_review_150.csv"))
    taxonomy = taxonomy_labels("configs/mood_labels.json")
    shard_paths = (checkpoint, annotations / "mood_checkpoint_1_of_2.csv")
    if args.command == "fingerprint":
        songs = load_training(processed / "train.parquet", processed / "split_assignments.csv")
        print(f"Training songs: {len(songs)}")
        print(f"Dataset SHA-256: {dataset_fingerprint(songs)}")
        return
    if args.command == "label":
        if not args.model:
            parser.error("--model is required for label")
        songs = load_training(processed / "train.parquet", processed / "split_assignments.csv")
        active_assignments = assignments
        active_checkpoint, active_output = checkpoint, output
        if args.shard is not None:
            shard_ids = two_shard_ids(assignments)[args.shard]
            songs = songs[songs["track_id"].isin(shard_ids)]
            active_assignments = [row for row in assignments if row["track_id"] in shard_ids]
            active_checkpoint = shard_paths[args.shard]
            active_output = annotations / f"train_mood_labels_{args.shard}_of_2.csv"
        template = Path("prompts/mood_labeling_v1.txt").read_text(encoding="utf-8")
        records = label_songs(songs, active_assignments, taxonomy, template, ollama_generate, args.model, "v1", active_checkpoint, active_output, args.batch_size, args.retries, args.max_chars)
        print(f"Labeled {sum(row['status'] == 'labeled' for row in records.values())}/{len(active_assignments)}")
    else:
        if args.command == "shards":
            paths = write_shard_manifests(assignments, annotations)
            print("Prepared: " + ", ".join(map(str, paths)))
        if args.command == "merge":
            records = combine_shards(assignments, shard_paths, set(taxonomy), output)
            print(f"Combined {len(records)}/{len(train_ids)} checkpoint rows")
        elif shard_paths[1].exists():
            records = combine_shards(assignments, shard_paths, set(taxonomy), output)
        else:
            records = {row["track_id"]: row for row in read_csv(checkpoint)}
        if args.command == "validate":
            validate_coverage(read_csv(output), train_ids, set(taxonomy))
            print(f"Validated {len(train_ids)} training labels")
        elif args.command == "sample":
            sample_review(assignments, records, review, args.seed)
            print(f"Prepared 150 review rows in {review}")
    if args.command in {"label", "sample", "report", "merge"}:
        write_report("reports/mood_label_quality.md", len(train_ids), records, read_csv(review), args.model or (next(iter(records.values()))["model"] if records else ""), "v1")


if __name__ == "__main__":
    main()
