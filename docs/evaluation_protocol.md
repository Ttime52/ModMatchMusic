# Retrieval evaluation protocol (Issue #6)

## Purpose and split discipline

This is a fixed set of 50 English prompts. English matches the current baseline
encoder and most lyrics in the catalog. Prompts cover direct moods, situations,
genre-plus-mood requests, ambiguous requests, very short requests, and short
contextual requests. The records live in `data/evaluation/test_prompts.jsonl`.
The file's current relevant IDs are assistant-curated candidates, not confirmed
gold labels.

Retrieval must search only `data/processed/test.parquet` (currently 532 tracks).
All candidate IDs were checked against this held-out corpus. The train and
validation splits are never part of the retrieval corpus. Do not use test songs
to train, tune hyperparameters, or select a checkpoint. Choose and freeze the
final checkpoint using train and validation data before generating its test
rankings. Keep prompts, relevance rules, and the success threshold fixed after
looking at test results. Run the final comparison once after human judgments are
complete.

## Relevance annotation and pooling

`relevance_rule` defines what counts as relevant for each prompt. Required genre
tags are hard constraints; prompts without a required genre have no genre
filter. `target_moods` are descriptive hints only: the catalog has no per-track
mood ground truth, so this project does not report mood classification
Macro-F1.

The initial candidates in `relevance_review.csv` are only a starting point. Once
the baseline and final fine-tuned model checkpoints are frozen, save each
model's ranked top-10 IDs for every prompt. Build one pooled review file from
both rankings and the initial candidates:

Generate rankings with the same predictor, changing only the encoder/checkpoint:

```bash
python -m src.evaluation.predict_retrieval \
  --encoder sentence-transformers/all-MiniLM-L6-v2 \
  --output results/predictions_baseline.jsonl

python -m src.evaluation.predict_retrieval \
  --encoder path/to/final-finetuned-checkpoint \
  --output results/predictions_finetuned.jsonl
```

The first command is the pretrained baseline. The second command must point to
the final checkpoint selected using validation data only.

```bash
python -m src.evaluation.pool_retrieval \
  --predictions baseline=results/predictions_baseline.jsonl \
               finetuned=results/predictions_finetuned.jsonl \
  --corpus data/processed/test.parquet \
  --k 10 \
  --output data/evaluation/relevance_review.csv
```

Review every row in the resulting CSV against the prompt rule and lyrics. Set
`review_decision` to `relevant` or `not_relevant`; use `reviewer_notes` to record
uncertainty or a disagreement. The pool includes every top-10 result from both
models, so all retrieved items used for Precision@10 are judged. Pooling does
not guarantee that every relevant song in the full 532-track corpus was found;
Recall@10 and MRR@10 therefore use the judged relevant items in this pool as
their denominator and must be reported as pooled metrics. Do not treat unpooled
songs as irrelevant. If baseline review starts before the final model is ready,
rerunning the pool builder with both rankings adds new rows and preserves
decisions already entered for existing prompt-track pairs.

After all pool rows have a decision and each prompt has at least one relevant
item, apply the judgments to the prompt file:

```bash
python -m src.evaluation.finalize_relevance \
  --prompts data/evaluation/test_prompts.jsonl \
  --review data/evaluation/relevance_review.csv
```

That command sets `relevant_track_ids` from the human decisions and marks each
prompt `reviewed`. A teammate should independently review a stratified sample
of 15 prompts; resolve any disagreements before finalizing.

## Metrics

- **Pooled Recall@10:** relevant retrieved IDs in the top 10 divided by all
  judged relevant IDs for that prompt in the pooled review set; macro-average
  across prompts.
- **Pooled Precision@10:** relevant IDs in the top 10 divided by 10; macro-
  average across prompts.
- **MRR@10:** reciprocal rank of the first relevant result within the first 10
  results (zero if none); macro-average across prompts.

No per-category score will be reported because prompt counts are unbalanced
across categories. No mood Macro-F1 will be reported because there are no
human-confirmed mood labels for held-out tracks. Genre tags are available in
the corpus but this issue evaluates retrieval, not a separate genre classifier.

## Scoring

Prediction JSONL must have one row per prompt with the exact prompt ID and
ranking order:

```json
{"id":"mood_01","retrieved_track_ids":["track-id-1","track-id-2"]}
```

Score only after human review has been finalized:

```bash
python -m src.evaluation.score_retrieval \
  --predictions results/predictions_baseline.jsonl \
  --corpus data/processed/test.parquet \
  --k 10 \
  --output results/evaluation/baseline.json
```

Repeat using the fine-tuned prediction file. The scorer checks prompt IDs,
review status, duplicate IDs, and whether retrieved and relevant track IDs
belong to the specified corpus. MRR is cut off at the same `k` as Recall and
Precision.

## Predeclared success threshold

The fine-tuned model counts as improving retrieval only if pooled Recall@10
improves by at least **0.05 absolute** and pooled MRR@10 improves by at least
**0.03 absolute** over the pretrained baseline. Report pooled Precision@10 as
well, but it has no threshold. Differences are on a 0–1 scale. Use validation
only for model and hyperparameter selection; apply this threshold to the single
final, frozen test comparison.

## Current status

The 50 prompts and candidate list have been moved to the test corpus and
checked for valid IDs, English lyrics, and required genres. The list remains
candidate-only. Baseline and final-model rankings still need to be pooled,
human relevance judgments and the independent teammate review are pending, and
the final metrics have not been computed. Issue #6 is not complete until those
steps are done.
