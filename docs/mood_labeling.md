# Mood labeling (Issue #7)

The eight allowed lyrical moods and their definitions are in `configs/mood_labels.json`. Labels describe emotional meaning in the lyrics, not musical sound. Genre and artist must not be used as proxies. Sad and romantic can overlap in heartbreak; sad and nostalgic can overlap in remembrance; hopeful can overlap with sad when recovery is explicit. Mark uncertain, ironic, contradictory, or insufficient lyrics for review. Do not guess a label to fill coverage.

## Local labeling

Prepare the existing cleaned and artist-isolated splits with `python -m src.data.clean` and `python -m src.data.split` if needed. Install a local Ollama server and a suitable multilingual instruction model before running:

```bash
python -m src.data.label_moods label --model YOUR_INSTALLED_MODEL
python -m src.data.label_moods validate
python -m src.data.label_moods sample
python -m src.data.label_moods report
```

The labeling command only calls Ollama on localhost. It sends lyrics to the local server, never to a third-party API. Ensure the server itself is configured for local processing. The prompt is `prompts/mood_labeling_v1.txt`; generation uses JSON mode and temperature zero. `--batch-size`, `--retries`, and `--max-chars` control processing. The default 12,000-character lyric limit marks truncated songs for review. A checkpoint is saved after each batch. Repeating the same command skips successful tracks and retries unresolved ones. Changing model, prompt, taxonomy, or lyric limit requires a new checkpoint path or archiving the previous checkpoint. No model is trained here.

`data/annotations/mood_checkpoint.csv` contains successful and unresolved records. `train_mood_labels.csv` is written only when all 4,000 training IDs have valid, resolved labels. It is joined by `track_id`. Annotation files contain no lyrics and are ignored by Git. Inspect and resolve checkpoint review rows locally before expecting complete coverage; the pipeline does not supply default labels.

## Split the 4,000 training songs between two people

Run `python -m src.data.label_moods shards` to write two deterministic files, `mood_track_ids_0_of_2.csv` and `mood_track_ids_1_of_2.csv`, with 2,000 IDs each. The first file contains the lexicographically first half of the existing training IDs. Neither file contains lyrics. Track IDs alone are insufficient for labeling: each worker must also have the matching `data/processed/train.parquet` locally, or recreate it from the same source data and split. Confirm permission before sharing any lyrics-bearing data.

A Git clone alone does not include `train.parquet` because processed Parquet files are ignored. On both machines, run `python -m src.data.label_moods fingerprint` and compare the 64-character dataset SHA-256. Matching values mean both workers have the same ordered track IDs and exact lyric text. The command prints no lyrics. If the hashes differ, stop before labeling and compare how each machine created the processed data.

Stop a currently running unsharded `label` command before switching to the split workflow. Its existing `mood_checkpoint.csv` belongs to shard 0 and will be reused, provided it has not reached any IDs in shard 1. Do not run two workers against that same checkpoint. On worker 0:

```bash
python -m src.data.label_moods label --model qwen3:4b-instruct --shard 0
```

On worker 1, using the same repository revision, split assignments, taxonomy, prompt, model, and labeling options:

```bash
python -m src.data.label_moods label --model qwen3:4b-instruct --shard 1
```

Worker 1 sends back only `data/annotations/mood_checkpoint_1_of_2.csv`. It contains IDs, mood labels, and reproducibility metadata, but no lyrics. Put it in the same local directory as worker 0's checkpoint, then run:

```bash
python -m src.data.label_moods merge
python -m src.data.label_moods validate
python -m src.data.label_moods sample
python -m src.data.label_moods report
```

The merge checks that IDs belong to the assigned half, are unique, and use the same configuration. `validate` passes only after both halves have all 4,000 resolved labels. Keep the checkpoint files private and outside Git. Never send the full training Parquet or lyrics through Git.

## Human review

`sample` draws 150 unique training IDs with seed 42 and creates `data/annotations/mood_review_150.csv`. It can be prepared before labeling; predicted moods will then be blank until the labeling run finishes and `sample` is repeated. A reviewer looks up each `track_id` in the local `data/processed/train.parquet` and reads its lyrics locally. The review CSV itself must not contain lyrics.

For each row, enter `human_moods` as a JSON array of 1 to 3 taxonomy labels (or `[]` if the lyrics lack evidence), `is_reasonable` as `true` or `false`, and a brief `review_notes` explanation for disagreements or ambiguity. A prediction is reasonable when all assigned moods are supported by the lyrics and none materially contradict the lyrics. A reviewer should pay particular attention to irony, quoted voices, multiple emotional arcs, and overlap among sad, romantic, nostalgic, and hopeful. Do not approve rows automatically. Keep raw lyrics and private notes outside version control.

After completing the file, run `python -m src.data.label_moods report`. The acceptance rate is reported only once all 150 rows have a human judgment. The target is at least 120 reasonable rows. If it is lower, summarize actual error patterns and problematic categories from review notes, then revise the taxonomy or prompt. Any prompt revision based on this sample requires a fresh independent sample for final quality evaluation. Automatically generated training labels remain unverified ground truth; use human-reviewed test data for final retrieval evaluation.
