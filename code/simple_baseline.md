# Simple Baseline: TF-IDF Music Recommendation System

## Overview

This module implements a simple baseline for music recommendation using Term Frequency-Inverse Document Frequency (TF-IDF) vectorization. The system performs text-based similarity matching over combined metadata fields including song title, artist name, genre, album, and lyrics.

## Method Description

The simple baseline employs a sparse TF-IDF representation to encode each song as a high-dimensional vector. Given a natural language query, the system:

1. Transforms the query into the same TF-IDF vector space
2. Computes cosine similarity between the query vector and all song vectors
3. Optionally applies rule-based filters for audio features (e.g., energy, tempo, acousticness)
4. Returns the top-K most similar songs

### Text Representation

For each song, a document string is constructed by concatenating:
- Song/track name
- Artist(s)
- Genre
- Album
- Lyrics (truncated to 200 tokens)

### Rule-Based Filtering

The system recognizes intent keywords in queries and applies corresponding audio feature constraints:

| Keyword | Audio Feature Constraints |
|---------|---------------------------|
| "heavy bass" | energy >= 0.7, loudness >= -6 dB, acousticness <= 0.3 |
| "chill" | energy <= 0.4, tempo <= 90, acousticness >= 0.5 |
| "upbeat" | energy >= 0.7, tempo >= 120 |
| "for running" | tempo 150-180, energy >= 0.7 |

## Requirements

### Dependencies

```bash
pip install pandas numpy scikit-learn kagglehub
```

### Dataset

The system uses the Spotify 900k dataset from Kaggle. Ensure you have Kaggle API credentials configured.

## Step-by-Step Usage Instructions

### Step 1: Environment Setup

Install the required Python packages:

```bash
pip install pandas numpy scikit-learn kagglehub
```

### Step 2: Download the Dataset

The script automatically downloads the dataset using `kagglehub`:

```python
import kagglehub

path = kagglehub.dataset_download("devdope/900k-spotify")
print("Path to dataset files:", path)
```

### Step 3: Load and Prepare Data

```python
import pandas as pd
import os
import glob

csv_files = glob.glob(os.path.join(path, "*.csv"))
data_path = csv_files[0]
df = pd.read_csv(data_path, low_memory=False)
print("Shape:", df.shape)
```

### Step 4: Fit the TF-IDF Baseline

Initialize and fit the baseline model with the following configuration:

```python
import numpy as np

state = fit_baseline_large(
    df,
    max_features=100_000,
    min_df=3,
    max_df=0.9,
    ngram_range=(1, 1),
    use_truncated_lyrics=True,
    dtype=np.float32
)
```

**Parameters:**
- `max_features`: Maximum vocabulary size (default: 100,000)
- `min_df`: Minimum document frequency threshold (default: 3)
- `max_df`: Maximum document frequency threshold (default: 0.9)
- `ngram_range`: N-gram range for tokenization (default: unigrams only)
- `use_truncated_lyrics`: Whether to truncate lyrics to 200 tokens (default: True)

### Step 5: Query the System

Use the `search_music()` function to retrieve recommendations:

```python
results = search_music("song by Lady GaGa", state, topk=3)
print(results)
```

**Function Parameters:**
- `query`: Natural language search query
- `state`: The fitted baseline state dictionary
- `topk`: Number of results to return (default: 10)
- `w_text`: Weight for text similarity score (default: 0.6)
- `w_struct`: Weight for structural/rule-based score (default: 0.4)

## Example Queries and Results

### Artist-Specific Query

```python
results = search_music("song by Lady GaGa", state, topk=3)
```

**Output:**

| Song | Artist(s) | Genre | Energy | Tempo | Score |
|------|-----------|-------|--------|-------|-------|
| Lady Gaga | Chief Keef | rap, hip hop, trap | 45 | 135 | 0.394 |
| Parking Lot Dialogue | Lady Gaga | electronic, synthpop, pop | 93 | 131 | 0.390 |
| Evry Time We Say Goodbye | Lady Gaga | electronic, synthpop, pop | 13 | 88 | 0.361 |

### Genre and Activity Query

```python
results = search_music("lofi relaxing for study", state, topk=3)
```

### Additional Example Queries

```python
# Genre-specific
results = search_music("I want some jazz", state, topk=3)
results = search_music("Some classic rock songs please", state, topk=3)

# Artist-specific
results = search_music("Songs by Taylor Swift", state, topk=3)
results = search_music("I want songs by Billie Eilish", state, topk=3)

# Activity-based
results = search_music("upbeat disco tracks", state, topk=3)
results = search_music("chill music for relaxation", state, topk=3)
```

## Reproducing Results

To reproduce the baseline evaluation results:

```bash
# 1. Clone or download the repository
# 2. Navigate to the code directory
cd code/

# 3. Run the simple baseline script in a Python environment or Jupyter notebook
python simple_baseline.py
```

Alternatively, in Google Colab:

1. Upload `simple_baseline.py` to Colab
2. Run all cells sequentially
3. The script will automatically download the dataset, fit the model, and display sample results

## Output Format

The `search_music()` function returns a pandas DataFrame with the following columns:

| Column | Description |
|--------|-------------|
| Song | Track name |
| Artist(s) | Artist name(s) |
| Genre | Genre label(s) |
| Energy | Audio energy feature (0-100) |
| Loudness (dB) | Audio loudness in decibels |
| Acousticness | Acoustic probability (0-100) |
| Tempo | Beats per minute |
| Danceability | Danceability score (0-100) |
| Valence | Musical positiveness (0-100) |
| sim_text | TF-IDF cosine similarity score |
| sim_struct | Rule-based structural score |
| score | Combined weighted score |

## Evaluation

The simple baseline achieved an average normalized factuality score of **60.67%** on a manually constructed test set of 50 natural language queries. See `output/scoring.md` for detailed evaluation methodology.

## References

- Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management*, 24(5), 513-523.
- Spotify Audio Features Documentation: https://developer.spotify.com/documentation/web-api/reference/get-audio-features
