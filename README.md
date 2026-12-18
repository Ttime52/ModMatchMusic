# ModMatchMusic
AI Personalized Playlist Maker

> Generate playlists from free-text mood and genre descriptions, using a model fine-tuned on song lyrics.


## Approach

(Architecture, data, fine-tuning method.)

## Results

(Baseline vs. fine-tuned comparison table, charts, example outputs.)

### Pretrained retrieval baseline

Run `notebooks/05_baseline_demo.ipynb` from the repository root or `notebooks/` after installing
`requirements.txt` and preparing `data/processed/train.parquet`. The notebook
loads the configured `sentence-transformers/all-MiniLM-L6-v2` encoder, encodes
the existing train split in batches, normalizes embeddings, and builds an exact
FAISS inner-product index. It saves the index and metadata under the ignored
`data/processed/baseline_index/` directory, then writes measured Top-50 search
latency to `results/baseline.csv`. Later runs load the saved index only when
the source catalog fingerprint still matches. Changes to lyrics, genres, or
song metadata trigger an index rebuild; the fingerprint does not store lyrics.

Search via `BaselineSearch.search(prompt, genre=None, k=10)` in
`src/models/baseline.py`. Genre matching is case-insensitive and supports the
cleaner's multiple genre labels. The score is cosine similarity. Invalid or
blank lyrics are skipped. Lyrics longer than the encoder's 256-token input
limit are truncated by Sentence Transformers; only the beginning is embedded.
No relevance labels are available, so `baseline.csv` records latency and genre
validation without invented relevance metrics. The train split is used as the
retrieval catalog; the validation and test splits remain separate for later
evaluation.

## Limitations

(Small song catalog, mood labels may be noisy, etc.)

## Mood labeling

See [the Issue #7 mood labeling workflow](docs/mood_labeling.md) for local LLM annotation, validation, and human review.

## Getting Started

1. Create and activate a virtual environment:

```bash
   # macOS / Linux / Git Bash
   python3.11 -m venv .venv
   source .venv/bin/activate

   # Windows (cmd)
   py -3.11 -m venv .venv
   .venv\Scripts\activate
```

2. Install dependencies:

```bash
   pip install -r requirements.txt
```

3. Run the tests:

```bash
   pytest
```

## Project Structure

```
├── app/          # Web UI
├── configs/      # Configuration files
├── data/         # Local data (not committed)
├── notebooks/    # Experiments and Colab notebooks
├── results/      # Metrics, tables, and small charts
├── src/          # Source code (data, models, api, utils)
└── tests/        # Unit tests
```

## Data License
The dataset is from Kaggle Datset: https://www.kaggle.com/datasets/nikhilnayak123/5-million-song-lyrics-dataset?resource=download and selected most viewed 5000 songs from genius.com
