# Cadence: A Conversational Music Recommendation System

A comparative study of natural language-based music recommendation approaches, evaluating retrieval methods from simple TF-IDF baselines to fine-tuned semantic embeddings with hybrid search.

## Overview

This project explores multiple approaches to recommending music from natural language queries, comparing their effectiveness on a dataset of 550K+ Spotify songs.

## Methodologies

### 1. Simple Baseline: TF-IDF Vector Search

A sparse vector approach using Term Frequency-Inverse Document Frequency:

- **Vectorization**: Combines song metadata (title, artist, genre, album, truncated lyrics) into TF-IDF vectors
- **Similarity**: Cosine similarity between query vector and song vectors
- **Filtering**: Rule-based audio feature constraints (e.g., energy, danceability thresholds)
- **Retrieval**: Top-K results after filtering

### 2. Strong Baseline: LLM with Web Search

Leverages instruction-tuned language models with real-time knowledge:

- **Model**: GPT-4o-mini with web search augmentation
- **Prompting**: Few-shot examples with structured output format
- **Advantage**: Access to world knowledge beyond the local dataset

### 3. Advanced: Fine-Tuned Embeddings + Vector Database

A hybrid search system combining semantic understanding with structured filtering:

#### Fine-Tuning Pipeline
- **Base Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Training Data**: ~20,000 music similarity pairs derived from the dataset
- **Loss Function**: Multiple Negatives Ranking Loss
- **Output**: Domain-adapted embeddings for music semantics

#### Vector Database Integration
- **Database**: Qdrant (cloud-hosted)
- **Indexing**: Dense vectors with payload indexes for metadata filtering
- **Hybrid Search**: Combines semantic similarity with structured constraints (genre, tempo, energy, etc.)

#### Search Strategies
| Strategy | Description |
|----------|-------------|
| Simple Cosine | Direct semantic similarity search |
| Hybrid (no LLM) | Semantic + metadata filters |
| Hybrid (LLM) | LLM parses query to constrain search space |

## Evaluation

### Metric: Factuality@3

Human-annotated evaluation measuring whether recommended songs are factually appropriate for the query.

**Scoring per query (0-3 points):**
- 3: All 3 recommendations appropriate
- 2: 2 of 3 appropriate
- 1: 1 of 3 appropriate
- 0: None appropriate

**Aggregate**: `(Total Points / 150) × 100%` across 50 test queries

### Test Query Categories
- Artist-specific queries
- Genre-specific queries
- Mood/activity-based queries

## Dataset

**Source**: [Spotify 900k Songs Dataset](https://www.kaggle.com/datasets/devdope/900k-spotify)

**Features include**:
- Audio characteristics (energy, danceability, valence, tempo, etc.)
- Metadata (artist, title, genre, album, lyrics)
- Activity labels (good for party, study, running, etc.)
- Pre-computed similarity relationships

## Project Structure

```
├── code/
│   ├── simple_baseline.py      # TF-IDF implementation
│   ├── strong_baseline.py      # LLM + web search
│   ├── cis_5300_extensions.py  # Fine-tuned embeddings + Qdrant
│   └── score.py                # Evaluation utilities
├── data/
│   └── data.md                 # Dataset documentation
└── output/
    └── *.csv                   # Evaluation results
```

## Requirements

```
pandas
numpy
scikit-learn
sentence-transformers
openai
qdrant-client
kagglehub
tqdm
```

## Usage

See individual documentation files in `code/` for setup and usage instructions:
- `simple_baseline.md`
- `strong_baseline.md`
- `cis_5300_extensions.md`

## License

MIT License - see [LICENSE](LICENSE) for details.
