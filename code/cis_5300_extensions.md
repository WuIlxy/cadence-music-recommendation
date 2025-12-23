# Cadence: Advanced Music Recommendation System with Fine-Tuned Embeddings

## Overview

Cadence is an advanced music recommendation system that combines fine-tuned sentence transformers with vector database retrieval. The system employs a hybrid search strategy that integrates dense semantic embeddings with structured metadata filtering, enabling nuanced natural language queries for music discovery.

## System Architecture

The system comprises the following components:

1. **Fine-tuned Sentence Transformer**: A domain-adapted embedding model trained on music similarity pairs
2. **Qdrant Vector Database**: Cloud-hosted vector storage with payload indexing for hybrid search
3. **LLM Query Parser**: GPT-based natural language understanding for extracting search constraints
4. **Hybrid Search Engine**: Combines cosine similarity with metadata filtering

## Requirements

### Dependencies

```bash
pip install qdrant-client sentence-transformers litellm openai kagglehub pandas numpy scikit-learn tqdm
```

### External Services

- **Qdrant Cloud**: Vector database hosting (free tier available)
- **OpenAI API**: For hybrid search query parsing
- **Kaggle API**: For dataset download

### Hardware Requirements

- GPU recommended for embedding generation (Google Colab GPU runtime sufficient)
- Approximately 2GB storage for embeddings and model files

## Quick Start (Pre-initialized System)

If the fine-tuned model, embeddings, and Qdrant collection are already configured, initialization requires minimal setup.

### Step 1: Configure Environment

```python
import os
from google.colab import userdata

os.environ["OPENAI_API_KEY"] = userdata.get('OPENAI_API_KEY')
QDRANT_API_KEY = userdata.get("QDRANT_API_KEY")
QDRANT_URL = userdata.get("QDRANT_URL")
```

### Step 2: Load Pre-trained Resources

```python
from google.colab import drive
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd

drive.mount('/content/drive')

# Load fine-tuned model
model = SentenceTransformer('/content/drive/MyDrive/music-embedder-finetuned')

# Load embeddings and metadata
GDRIVE_SAVE_PATH = '/content/drive/MyDrive/music_rag_data'
embeddings = np.load(f'{GDRIVE_SAVE_PATH}/embeddings.npz')['embeddings']
df_subset = pd.read_parquet(f'{GDRIVE_SAVE_PATH}/df_subset.parquet')
```

### Step 3: Connect to Qdrant

```python
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

collection_name = "music_recommendations"
```

### Step 4: Initialize Search Systems

```python
simple_searcher = SimpleCosineSearch(qdrant_client, collection_name, model)
hybrid_searcher = HybridMusicSearch(qdrant_client, collection_name, model, use_llm_parsing=True)

def simple_search(query, top_k=10):
    return simple_searcher.search(query, top_k)

def hybrid_search(query, top_k=10):
    return hybrid_searcher.hybrid_search(query, top_k)
```

### Step 5: Launch Interactive Interface

```python
cadence = CadenceMusicChatbot(
    qdrant_client,
    collection_name,
    model,
    search_mode='hybrid'
)

cadence.chat_loop()
```

---

## Full Setup from Scratch

### Prerequisites

**Required Accounts:**
- Google Colab account (or local Python environment with GPU)
- Qdrant Cloud account (https://cloud.qdrant.io)
- OpenAI API key
- Kaggle API credentials

### Step 1: Configure API Keys

Add credentials to Google Colab Secrets or environment variables:

```python
import os
from google.colab import userdata

os.environ["OPENAI_API_KEY"] = userdata.get('OPENAI_API_KEY')
QDRANT_API_KEY = userdata.get("QDRANT_API_KEY")
QDRANT_URL = userdata.get("QDRANT_URL")
```

### Step 2: Download Dataset

```python
import kagglehub

path = kagglehub.dataset_download("devdope/900k-spotify")
print(f"Dataset downloaded to: {path}")
```

The dataset contains:
- 551,443 songs with comprehensive metadata
- Lyrics text for semantic matching
- Audio features: energy, danceability, tempo, valence
- Activity labels and similar song relationships

### Step 3: Preprocess Data

```python
import pandas as pd
import os

files = os.listdir(path)
data_file = os.path.join(path, files[1])
df = pd.read_csv(data_file)

# Data cleaning and text representation construction
# Handle missing values
# Create combined text representations using song_to_text()
```

### Step 4: Fine-Tune Sentence Transformer

```python
from google.colab import drive
drive.mount('/content/drive')

MODEL_SAVE_PATH = "./music-embedder-finetuned"
GDRIVE_MODEL_PATH = "/content/drive/MyDrive/music-embedder-finetuned"
FORCE_RETRAIN = False

model = load_or_train_model()
```

**Training Configuration:**
- Base model: `sentence-transformers/all-MiniLM-L6-v2`
- Loss function: Multiple Negatives Ranking Loss
- Training pairs: Up to 20,000 similar song pairs stratified by genre
- Training epochs: 3

**Note:** Initial training requires approximately 30-40 minutes on GPU. Subsequent loads from Google Drive complete in approximately 10 seconds.

### Step 5: Generate Embeddings

```python
USE_FULL_DATASET = True

embeddings = model.encode(
    df_subset['text_representation'].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

# Save to Google Drive
GDRIVE_SAVE_PATH = '/content/drive/MyDrive/music_rag_data'
save_to_gdrive(embeddings, df_subset)
```

**Note:** Full dataset embedding generation requires approximately 90-120 minutes.

### Step 6: Create Qdrant Collection

```python
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

collection_name = "music_recommendations"
vector_size = embeddings.shape[1]

qdrant_client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=vector_size,
        distance=Distance.COSINE
    )
)
```

### Step 7: Upload Data to Qdrant

```python
from qdrant_client.models import PointStruct
from tqdm import tqdm

points = []
for idx, (_, row) in enumerate(tqdm(df_subset.iterrows(), total=len(df_subset))):
    payload = {
        "song": str(row.get('song', '')),
        "artist": str(row.get('Artist(s)', '')),
        "genre": str(row.get('Genre', '')),
        "text": str(row.get('text', ''))[:2000],
        "energy": row.get('Energy'),
        "danceability": row.get('Danceability'),
        "positiveness": row.get('Positiveness'),
        "tempo": row.get('Tempo'),
        "good_for_party": row.get('Good for Party', 0),
        "good_for_running": row.get('Good for Running', 0),
    }

    points.append(
        PointStruct(
            id=idx,
            vector=embeddings[idx].tolist(),
            payload=payload
        )
    )

# Upload in batches
batch_size = 250
for i in tqdm(range(0, len(points), batch_size)):
    batch = points[i:i+batch_size]
    qdrant_client.upsert(collection_name=collection_name, points=batch)
```

**Note:** Upload process requires approximately 10-20 minutes for 551k songs.

### Step 8: Create Payload Indexes

**Critical:** Payload indexes are required for hybrid search functionality.

```python
from qdrant_client.models import PayloadSchemaType, TextIndexParams

# Increase timeout for index creation
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=3600
)

print("Creating payload indexes...")

# String indexes
qdrant_client.create_payload_index(
    collection_name=collection_name,
    field_name="artist",
    field_schema=PayloadSchemaType.KEYWORD
)

# Genre as TEXT index (enables substring matching for multi-genre fields)
qdrant_client.create_payload_index(
    collection_name=collection_name,
    field_name="genre",
    field_schema=TextIndexParams(
        type="text",
        tokenizer="word",
        min_token_len=2,
        max_token_len=20,
        lowercase=True
    )
)

# Numeric indexes for audio features
for field in ["energy", "danceability", "positiveness", "tempo"]:
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name=field,
        field_schema=PayloadSchemaType.INTEGER
    )

# Activity indexes
activity_fields = [
    "good_for_party",
    "good_for_work_study",
    "good_for_relaxation_meditation",
    "good_for_exercise",
    "good_for_running",
    "good_for_driving",
    "good_for_social_gatherings",
    "good_for_morning_routine"
]

for field in activity_fields:
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name=field,
        field_schema=PayloadSchemaType.INTEGER
    )

print("All indexes created successfully")
```

**Note:** Index creation requires approximately 5-10 minutes. Indexes can be added to existing collections without re-uploading data.

### Step 9: Verify Setup

```python
collection_info = qdrant_client.get_collection(collection_name)
print(f"Total points: {collection_info.points_count}")

if collection_info.payload_schema:
    print(f"Indexed fields: {len(collection_info.payload_schema)}")
    for field_name in collection_info.payload_schema.keys():
        print(f"  - {field_name}")
```

**Expected Output:**
```
Total points: 551443
Indexed fields: 14
  - artist
  - genre
  - energy
  - danceability
  - positiveness
  - tempo
  - good_for_party
  - good_for_running
  ...
```

---

## Usage Guide

### Interactive Chatbot Interface

```python
cadence = CadenceMusicChatbot(
    qdrant_client,
    collection_name,
    model,
    search_mode='hybrid'
)

cadence.chat_loop()
```

**Interface Commands:**
- `/simple` - Switch to simple cosine similarity search
- `/hybrid` - Switch to hybrid search (recommended)
- `exit`, `quit`, `bye` - End conversation

### Example Queries

**Artist-specific queries:**
```
You: Songs by Taylor Swift
You: I want some Billie Eilish
You: Give me Beyonce music
```

**Genre queries:**
```
You: I want some Jazz
You: Play me some heavy metal
You: lofi relaxing songs
You: I need some funk
```

**Activity-based queries:**
```
You: Songs for running
You: Music for studying
You: Wedding songs
You: Driving music for a road trip
You: Yoga and meditation tracks
```

**Multi-attribute queries:**
```
You: Upbeat electronic songs for driving at night
You: Sad soul songs with slow tempo
You: Energetic hip hop for working out
You: lofi relaxing songs for study
```

### Programmatic API

```python
# Direct search
query = "upbeat pop songs for workout"
results = hybrid_search(query, top_k=5)

# Display results
for i, result in enumerate(results, 1):
    print(f"{i}. {result.payload['song']} by {result.payload['artist']}")
    print(f"   Genre: {result.payload['genre']}")
    print(f"   Energy: {result.payload['energy']}")
    print()

# Generate conversational response
response = generate_conversational_response(query, results)
print(f"Cadence: {response}")
```

---

## Search Modes

### Simple Cosine Search

Pure vector similarity search without metadata filtering.

**Characteristics:**
- Fast execution
- Best for artist queries and semantic matching
- No structured attribute filtering

```python
results = simple_search("songs about heartbreak", top_k=10)
```

### Hybrid Search

Combines vector similarity with LLM-parsed metadata filters.

**Characteristics:**
- Higher accuracy for attribute-specific queries
- Automatic extraction of genre, energy, tempo, and activity constraints
- Recommended for production use

```python
results = hybrid_search("high energy electronic for workout", top_k=10)
```

**Detected filters example:** `{'genre': 'electronic', 'energy_min': 70, 'good_for_exercise': 1}`

---

## Reproducing Results

### Command Line Execution

```bash
# 1. Clone the repository
git clone <repository-url>
cd code/

# 2. Install dependencies
pip install qdrant-client sentence-transformers litellm openai kagglehub pandas numpy scikit-learn tqdm

# 3. Set environment variables
export OPENAI_API_KEY="your-key"
export QDRANT_API_KEY="your-key"
export QDRANT_URL="your-url"

# 4. Run the notebook (recommended: Google Colab with GPU)
```

### Google Colab Execution

1. Open `cis_5300_extensions.ipynb` in Google Colab
2. Enable GPU runtime (Runtime > Change runtime type > GPU)
3. Add API keys to Colab Secrets
4. Execute cells sequentially

---

## Technical Specifications

### Model Architecture

| Component | Specification |
|-----------|---------------|
| Base Model | all-MiniLM-L6-v2 |
| Embedding Dimension | 384 |
| Fine-tuning Loss | Multiple Negatives Ranking Loss |
| Training Pairs | 20,000 similar song pairs |

### Dataset Statistics

| Metric | Value |
|--------|-------|
| Total Songs | 551,443 |
| Features per Song | 39 |
| Indexed Fields | 14 |
| Vector Dimension | 384 |

### Performance Metrics

| Operation | Duration |
|-----------|----------|
| Model fine-tuning | 30-40 minutes (first time) |
| Embedding generation | 90-120 minutes (full dataset) |
| Qdrant upload | 10-20 minutes |
| Index creation | 5-10 minutes |
| **Subsequent initialization** | **2-3 minutes** |

---

## References

- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP-IJCNLP 2019*.
- Qdrant Documentation: https://qdrant.tech/documentation/
- Sentence Transformers Documentation: https://www.sbert.net/
- Henderson, M., et al. (2017). Efficient natural language response suggestion for smart reply. *arXiv:1705.00652*.
