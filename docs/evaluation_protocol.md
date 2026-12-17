# Retrieval evaluation protocol (Issue #6)

## Purpose and split discipline

This is a fixed, manually authored set of 50 English prompts. English matches
the current baseline encoder and the majority of the lyric catalog. Prompts
cover direct moods, situations, genre-plus-mood requests, ambiguous requests,
very short requests, and short contextual requests. The prompt records are in
`data/evaluation/test_prompts.jsonl`.

The held-out songs in `data/processed/test.parquet` must not be used to train,
fit, or choose a checkpoint or hyperparameter. Model development and checkpoint
selection use the training and validation splits. The manual prompt relevance
judgments are fixed before training results are reviewed; after model selection,
the final model and baseline are evaluated on this test set once. Do not revise
prompts, relevance rules, or thresholds in response to test scores.

## Relevance annotation

Each record contains a prompt, category, target mood hints, any required genre,
and a written `relevance_rule`. That rule is authoritative for human judgment:
a song is relevant only when its lyrics satisfy the stated mood/theme and every
required genre matches the song's canonical genre tags. No genre requirement
means genre is unrestricted. `relevant_track_ids` will contain the catalog IDs
judged relevant for that prompt. The current IDs are assistant-curated
candidates, not confirmed human gold labels. Review the lyrics in the local
train catalog and set `review_status` to `reviewed` only after the relevance
decisions for that prompt are confirmed. Do not score a prompt with an empty or
unreviewed gold set. Keep lyric text out of this annotation file and all reports.

The primary annotator should review all candidate IDs. At least one teammate
should independently review a stratified sample of 15 prompts and their
relevance decisions. Record disagreements, resolve them before training, and
update the affected records' `review_status` to `reviewed` after agreement.

## Metrics

- **Recall@10:** for each prompt, relevant retrieved IDs in the first 10 divided
  by all judged relevant IDs. Report the unweighted mean across prompts.
- **MRR:** reciprocal rank of the first relevant result for each prompt (zero
  when none appears), averaged equally across prompts.
- **Macro-F1:** multi-label genre/mood F1 averaged over the fixed label space
  `country`, `hip-hop`, `other`, `pop`, `r&b`, `rock`, `sad`, `happy`, `calm`,
  `energetic`, `romantic`, `angry`, `nostalgic`, `hopeful`. A label with no
  true or predicted positives has F1 zero. Compute this on the same held-out
  song examples for both models.

Metric implementations and toy examples live in `src/evaluation/metrics.py`
and `tests/test_evaluation_metrics.py`.

## Running retrieval metrics

First create a prediction JSONL with one row per prompt, preserving the exact
prompt IDs and ranking order. Each row has this shape:

```json
{"id":"mood_01","retrieved_track_ids":["track-id-1","track-id-2"]}
```

After every prompt has human-judged `relevant_track_ids`, run:

```bash
python -m src.evaluation.score_retrieval \
  --predictions results/predictions_baseline.jsonl \
  --k 10 \
  --output results/evaluation/baseline.json
```

The command refuses to score if any prompt lacks relevance judgments, has not
been marked `reviewed`, or if prediction IDs do not match the prompt set.
Repeat with a separate prediction file for the fine-tuned model. For a quick
toy example of the metric functions, run `pytest tests/test_evaluation_metrics.py`.

## Predeclared success threshold

Before any fine-tuning run, the fine-tuned model will count as improving
retrieval only if it gains at least **0.05 absolute Recall@10** and **0.03
absolute MRR** over the pretrained baseline, while macro-F1 is no more than
**0.01 absolute below** baseline. Report all three values even if the threshold
is missed. These are absolute score differences on a 0–1 scale, not percentages.
Use validation only for model or hyperparameter selection; apply the threshold
to the one-time final test evaluation.

## Current status

The 50 prompts, categories, label hints, relevance rules, and 225 candidate
track IDs are prepared. IDs were checked against the train catalog and required
genre tags. Human review of the candidate labels and the teammate's independent
review remain pending, so the set is not ready for model evaluation yet.
