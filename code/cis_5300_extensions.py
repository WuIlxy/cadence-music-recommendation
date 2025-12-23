# # Cadence: Music Recommendation RAG System
# 
# Hybrid retrieval system combining structured filtering with semantic search on fine-tuned embeddings.

# ## Install Dependencies

!pip install qdrant-client sentence-transformers litellm openai kagglehub pandas numpy scikit-learn tqdm

import os
os.environ["WANDB_DISABLED"] = "true"

# ## Import Libraries and Setup

import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
import kagglehub

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from litellm import completion
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from google.colab import userdata

os.environ["OPENAI_API_KEY"] = userdata.get('OPENAI_API_KEY')
QDRANT_API_KEY = userdata.get("QDRANT_API_KEY")
QDRANT_URL = userdata.get("QDRANT_URL")

print("Environment configured")

# ## Download and Load Dataset

path = kagglehub.dataset_download("devdope/900k-spotify")
print(f"Dataset downloaded to: {path}")

import os
files = os.listdir(path)
print(f"Available files: {files}")

data_file = os.path.join(path, files[0])

try:
    df = pd.read_csv(data_file)
    print(f"Loaded {len(df)} songs from CSV")
except:
    df = pd.read_json(data_file)
    print(f"Loaded {len(df)} songs from JSON")

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
df.head()

# ## Data Preprocessing

print(f"Missing values before cleaning:\n{df.isnull().sum()}")

# Handle lyrics/text column
if 'text' in df.columns:
    df['text'] = df['text'].fillna('')
elif 'lyrics' in df.columns:
    df['lyrics'] = df['lyrics'].fillna('')
    df['text'] = df['lyrics']

# Column name mapping
col_mapping = {
    'artist': 'Artist(s)',
    'artists': 'Artist(s)',
    'track_name': 'song',
    'name': 'song',
    'genre': 'Genre',
    'lyrics': 'text',
    'valence': 'Positiveness',
    'energy': 'Energy',
    'danceability': 'Danceability'
}

for old_col, new_col in col_mapping.items():
    if old_col in df.columns and new_col not in df.columns:
        df[new_col] = df[old_col]

# Fill missing values for numeric fields with neutral defaults
# This ensures the improved song_to_text() doesn't break
numeric_fields = {
    'Energy': 50,              # Neutral energy
    'Danceability': 50,        # Neutral danceability
    'Positiveness': 50         # Neutral mood
}

for field, default_value in numeric_fields.items():
    if field in df.columns:
        df[field] = df[field].fillna(default_value)
        print(f"Filled {df[field].isna().sum()} missing values in {field} with {default_value}")

# Keep only songs with lyrics
df = df[df['text'].str.len() > 50].copy()

print(f"\nCleaned dataset: {len(df)} songs with lyrics")
print(f"Columns: {df.columns.tolist()}")

# ## Create Song Text Representations

def song_to_text(row):
    parts = []

    if pd.notna(row.get('song')):
        parts.append(str(row['song']))
    if pd.notna(row.get('Artist(s)')):
        parts.append(f"by {row['Artist(s)']}")

    if pd.notna(row.get('Genre')):
        parts.append(f"Genre: {row['Genre']}")
    if pd.notna(row.get('emotion')):
        parts.append(f"Emotion: {row['emotion']}")

    energy = row.get('Energy')
    if isinstance(energy, (int, float)):
        if energy >= 80:
            parts.append("High energy")
        elif energy >= 50:
            parts.append("Medium energy")
        else:
            parts.append("Low energy")

    dance = row.get('Danceability')
    if isinstance(dance, (int, float)):
        if dance >= 70:
            parts.append("Very danceable")
        elif dance <= 30:
            parts.append("Not very danceable")

    valence = row.get('Positiveness')
    if isinstance(valence, (int, float)):
        if valence >= 70:
            parts.append("Positive mood")
        elif valence <= 30:
            parts.append("Dark or sad mood")

    tempo = row.get('Tempo')
    if isinstance(tempo, (int, float)):
        if tempo < 90:
            parts.append("Slow tempo")
        elif tempo < 120:
            parts.append("Moderate tempo")
        elif tempo < 140:
            parts.append("Upbeat tempo")
        else:
            parts.append("Fast tempo")

    context_map = {
        'Good for Party': 'Good for parties',
        'Good for Relaxation/Meditation': 'Good for relaxation',
        'Good for Work/Study': 'Good for studying',
        'Good for Exercise': 'Good for exercise',
        'Good for Running': 'Good for running',
        'Good for Driving': 'Good for driving',
        'Good for Social Gatherings': 'Good for social gatherings',
        'Good for Morning Routine': 'Good for mornings'
    }

    for col, label in context_map.items():
        if row.get(col) == 1:
            parts.append(label)
            break

    if pd.notna(row.get('text')):
        lyrics = str(row['text']).strip()
        if lyrics:
            parts.append(f"Lyrics: {lyrics}")

    return ". ".join(parts)

print("Creating text representations...")
df['text_representation'] = df.apply(song_to_text, axis=1)

print("Example text representations:")
for i in range(min(3, len(df))):
    print(f"{i+1}. {df.iloc[i]['text_representation'][:300]}...")

print(f"Created text representations for {len(df)} songs")

# ## Fine-tune Sentence Transformer

from google.colab import drive
drive.mount('/content/drive')

import os
from pathlib import Path

# Configuration
MODEL_SAVE_PATH = "./music-embedder-finetuned"
GDRIVE_MODEL_PATH = "/content/drive/MyDrive/music-embedder-finetuned"  # Google Drive backup
MAX_TRAINING_PAIRS = 20000
FORCE_RETRAIN = False  # Set to True to retrain even if model exists

has_similar_songs = 'Similar Song 1' in df.columns
training_examples = []

def model_exists(path):
    """Check if a trained model exists at the given path"""
    return os.path.exists(path) and os.path.exists(os.path.join(path, "config.json"))

def load_or_train_model():
    """Load existing model or train a new one"""

    # Check if model exists locally
    if not FORCE_RETRAIN and model_exists(MODEL_SAVE_PATH):
        print(f"Found existing fine-tuned model at {MODEL_SAVE_PATH}")
        print("Loading model...")
        model = SentenceTransformer(MODEL_SAVE_PATH)
        print("Model loaded successfully!")
        return model

    # Check if model exists in Google Drive (if mounted)
    if not FORCE_RETRAIN and model_exists(GDRIVE_MODEL_PATH):
        print(f"Found fine-tuned model in Google Drive")
        print("Copying from Google Drive to local...")
        import shutil
        shutil.copytree(GDRIVE_MODEL_PATH, MODEL_SAVE_PATH)
        print("Loading model...")
        model = SentenceTransformer(MODEL_SAVE_PATH)
        print("Model loaded successfully!")
        return model

    # No existing model found - need to train
    print("No pre-trained model found. Starting training...")

    if not has_similar_songs:
        print("No similar songs data found. Using base sentence transformer.")
        return SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

    # Build training pairs
    print("Found similar songs data - preparing training pairs...")

    df_with_similar = df[
        df['Similar Song 1'].notna() |
        df['Similar Song 2'].notna() |
        df['Similar Song 3'].notna()
    ].copy()
    print(f"Total songs with similar songs data: {len(df_with_similar)}")

    if len(df_with_similar) > MAX_TRAINING_PAIRS:
        print(f"Sampling {MAX_TRAINING_PAIRS} songs for training (stratified by genre)...")
        if 'Genre' in df_with_similar.columns:
            df_sampled = df_with_similar.groupby('Genre', group_keys=False).apply(
                lambda x: x.sample(min(len(x), max(1, int(MAX_TRAINING_PAIRS * len(x) / len(df_with_similar)))))
            ).sample(n=min(MAX_TRAINING_PAIRS, len(df_with_similar)), random_state=42)
        else:
            df_sampled = df_with_similar.sample(n=MAX_TRAINING_PAIRS, random_state=42)
    else:
        df_sampled = df_with_similar

    print(f"Using {len(df_sampled)} songs for training")

    training_examples = []
    for idx, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc="Building training pairs"):
        anchor_text = row['text_representation']

        for i in [1, 2, 3]:
            sim_artist_col = f'Similar Artist {i}'
            sim_song_col = f'Similar Song {i}'

            if sim_artist_col in row and sim_song_col in row:
                if pd.notna(row[sim_artist_col]) and pd.notna(row[sim_song_col]):
                    sim_artist = str(row[sim_artist_col])
                    sim_song = str(row[sim_song_col])

                    if sim_artist and sim_song:
                        positive_text = f"{sim_song} by {sim_artist}"
                        training_examples.append(InputExample(texts=[anchor_text, positive_text]))

    print(f"Created {len(training_examples)} training pairs from {len(df_sampled)} songs")

    if len(training_examples) < 100:
        print("Not enough training pairs. Using base model.")
        return SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

    # Train the model
    base_model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
    train_dataloader = DataLoader(training_examples, batch_size=16, shuffle=True)
    train_loss = losses.MultipleNegativesRankingLoss(base_model)

    if len(training_examples) < 5000:
        epochs = 5
    elif len(training_examples) < 20000:
        epochs = 3
    else:
        epochs = 2

    print(f"Training with {len(training_examples)} pairs for {epochs} epochs")

    base_model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=100,
        output_path=MODEL_SAVE_PATH,
        show_progress_bar=True
    )

    model = SentenceTransformer(MODEL_SAVE_PATH)
    print("Fine-tuning complete!")

    # Try to backup to Google Drive
    try:
        if os.path.exists("/content/drive/MyDrive"):
            print("Backing up model to Google Drive...")
            import shutil
            if os.path.exists(GDRIVE_MODEL_PATH):
                shutil.rmtree(GDRIVE_MODEL_PATH)
            shutil.copytree(MODEL_SAVE_PATH, GDRIVE_MODEL_PATH)
            print(f"Model backed up to {GDRIVE_MODEL_PATH}")
    except Exception as e:
        print(f"Could not backup to Google Drive: {e}")
        print("  (Mount Google Drive to enable automatic backups)")

    return model

# Load or train the model
model = load_or_train_model()
print(f"\nModel ready: {model}")

# ## Generate Embeddings

USE_FULL_DATASET = True

if not USE_FULL_DATASET:
    df_subset = df.head(10000).copy()
    print(f"Using subset of {len(df_subset)} songs for demo")
else:
    df_subset = df.copy()
    print(f"Using full dataset: {len(df_subset)} songs")

print("Generating embeddings...")
embeddings = model.encode(
    df_subset['text_representation'].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding dimension: {embeddings.shape[1]}")

GDRIVE_SAVE_PATH = '/content/drive/MyDrive/music_rag_data'

def save_to_gdrive(embeddings, df_subset):
    """Save to Google Drive"""
    from pathlib import Path

    # Create directory
    Path(GDRIVE_SAVE_PATH).mkdir(parents=True, exist_ok=True)

    # Save embeddings (compressed)
    np.savez_compressed(f'{GDRIVE_SAVE_PATH}/embeddings.npz', embeddings=embeddings)
    print(f"Saved embeddings to Google Drive")

    # Save dataframe
    df_subset.to_parquet(f'{GDRIVE_SAVE_PATH}/df_subset.parquet')
    print(f"Saved dataframe to Google Drive")

    print(f"\nData saved to: {GDRIVE_SAVE_PATH}")

# Save
save_to_gdrive(embeddings, df_subset)

GDRIVE_SAVE_PATH = '/content/drive/MyDrive/music_rag_data'
def load_from_gdrive():
    """Load from Google Drive"""
    from google.colab import drive

    # Mount if not already mounted
    if not Path('/content/drive').exists():
        drive.mount('/content/drive')

    # Load embeddings
    loaded = np.load(f'{GDRIVE_SAVE_PATH}/embeddings.npz')
    embeddings = loaded['embeddings']
    print(f"Loaded embeddings: {embeddings.shape}")

    # Load dataframe
    df_subset = pd.read_parquet(f'{GDRIVE_SAVE_PATH}/df_subset.parquet')
    print(f"Loaded dataframe: {len(df_subset)} rows")

    return embeddings, df_subset

embeddings, df_subset = load_from_gdrive()

# ## Setup Qdrant

# Load Qdrant credentials from Colab secrets
QDRANT_URL = userdata.get("QDRANT_URL")
QDRANT_API_KEY = userdata.get("QDRANT_API_KEY")

# Connect to Qdrant
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

collection_name = "music_recommendations"
vector_size = embeddings.shape[1]

# Check if collection exists and skip if it does
if qdrant_client.collection_exists(collection_name):
    print(f"Collection '{collection_name}' already exists. Skipping creation.")
else:
    # Create the collection
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )
    print(f"Collection '{collection_name}' created with vector size {vector_size}.")

print("Preparing points with metadata...")

points = []
for idx, (_, row) in enumerate(tqdm(df_subset.iterrows(), total=len(df_subset), desc="Creating points")):
    payload = {
        "song": str(row.get('song', '')),
        "artist": str(row.get('Artist(s)', '')),
        "genre": str(row.get('Genre', '')),
        "text": str(row.get('text', ''))[:2000],
        "text_representation": str(row.get('text_representation', ''))[:2000],
    }

    optional_fields = [
        'emotion', 'Album', 'Release Date', 'Energy', 'Danceability',
        'Positiveness', 'Tempo', 'Loudness (db)', 'Popularity', 'Explicit',
        'Good for Party', 'Good for Work/Study', 'Good for Relaxation/Meditation',
        'Good for Exercise', 'Good for Running', 'Good for Driving',
        'Good for Social Gatherings', 'Good for Morning Routine'
    ]

    for field in optional_fields:
        if field in row and pd.notna(row[field]):
            value = row[field]
            if isinstance(value, (int, float, bool)):
                payload[field.lower().replace(' ', '_').replace('/', '_')] = value
            else:
                payload[field.lower().replace(' ', '_').replace('/', '_')] = str(value)

    points.append(
        PointStruct(
            id=idx,
            vector=embeddings[idx].tolist(),
            payload=payload
        )
    )

batch_size = 250
print(f"Uploading {len(points)} points to Qdrant in batches of {batch_size}...")

for i in tqdm(range(0, len(points), batch_size), desc="Uploading batches"):
    batch = points[i:i+batch_size]
    qdrant_client.upsert(
        collection_name=collection_name,
        points=batch
    )

print("All songs uploaded to Qdrant")

collection_info = qdrant_client.get_collection(collection_name)
print(f"Collection info: {collection_info.points_count} points")

# ## Implement Hybrid Retrieval

import re
import json
from typing import List, Dict, Any
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny, Range
from litellm import completion

class SimpleCosineSearch:
    """
    Basic cosine similarity search - pure vector search with no filters.
    """

    def __init__(self, qdrant_client, collection_name, model):
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name
        self.model = model

    def search(self, query: str, top_k: int = 10) -> List[Any]:
        """
        Perform pure vector search using cosine similarity

        Strategy:
        1. Generate query embedding
        2. Search for nearest neighbors
        3. Return results (no filtering, no re-ranking)
        """

        # Generate query embedding
        query_embedding = self.model.encode(query, normalize_embeddings=True).tolist()

        # Perform vector search
        try:
            search_results = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=top_k,
                with_payload=True
            ).points

            return search_results

        except Exception as e:
            print(f"Search error: {e}")
            return []

class HybridMusicSearch:
    """
    Advanced hybrid search combining:
    1. LLM-based query parsing for natural language understanding
    2. Semantic vector search for content similarity
    3. Metadata filtering for precise matching
    4. Fuzzy artist matching for robustness

    ENHANCEMENTS:
    - Improved activity detection for "for [activity]" patterns
    - Better LLM prompt with more examples
    - Enhanced rule-based fallback
    - All indexes created - full functionality
    """

    def __init__(self, qdrant_client, collection_name, model, use_llm_parsing=True):
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name
        self.model = model
        self.use_llm_parsing = use_llm_parsing

        self.unindexed_fields = set()

        # Genre variations and mappings
        self.genre_mappings = {
            'hip hop': ['hip hop', 'hip-hop', 'rap'],
            'hip-hop': ['hip hop', 'hip-hop', 'rap'],
            'rap': ['hip hop', 'hip-hop', 'rap'],
            'r&b': ['r&b', 'rnb', 'r and b'],
            'rnb': ['r&b', 'rnb', 'r and b'],
            'edm': ['edm', 'electronic', 'dance'],
            'electronic': ['electronic', 'edm', 'electro'],
            'alt rock': ['alternative', 'alt rock', 'alternative rock'],
            'alternative': ['alternative', 'alt rock', 'alternative rock'],
            'alternative rock': ['alternative', 'alt rock', 'alternative rock'],
            'indie': ['indie', 'indie rock', 'indie pop'],
            'k-pop': ['k-pop', 'kpop', 'korean pop', 'pop'],
            'kpop': ['k-pop', 'kpop', 'korean pop', 'pop'],
            'lofi': ['lofi', 'lo-fi', 'chillhop'],
            'lo-fi': ['lofi', 'lo-fi', 'chillhop'],
            'dance': ['dance', 'electronic', 'edm'],
        }

        # Activity to metadata field mappings
        self.activity_mappings = {
            'party': 'good_for_party',
            'parties': 'good_for_party',
            'wedding': 'good_for_social_gatherings',
            'social': 'good_for_social_gatherings',
            'workout': 'good_for_exercise',
            'exercise': 'good_for_exercise',
            'gym': 'good_for_exercise',
            'running': 'good_for_running',
            'run': 'good_for_running',
            'jogging': 'good_for_running',
            'jog': 'good_for_running',
            'study': 'good_for_work_study',
            'studying': 'good_for_work_study',
            'work': 'good_for_work_study',
            'focus': 'good_for_work_study',
            'relax': 'good_for_relaxation_meditation',
            'relaxing': 'good_for_relaxation_meditation',
            'relaxation': 'good_for_relaxation_meditation',
            'meditation': 'good_for_relaxation_meditation',
            'meditate': 'good_for_relaxation_meditation',
            'yoga': 'good_for_relaxation_meditation',
            'sleep': 'good_for_relaxation_meditation',
            'fall asleep': 'good_for_relaxation_meditation',
            'driving': 'good_for_driving',
            'drive': 'good_for_driving',
            'road trip': 'good_for_driving',
            'morning': 'good_for_morning_routine',
        }

        # Words that should NOT be treated as artist names
        self.non_artist_words = {
            'guitar', 'piano', 'drums', 'bass', 'vocal', 'instrumental',
            'song', 'songs', 'music', 'track', 'tracks', 'piece', 'pieces',
            'some', 'any', 'give', 'play', 'need', 'want',
            # Add all genre names to prevent them being detected as artists
            'jazz', 'rock', 'pop', 'hip hop', 'electronic', 'classical',
            'country', 'metal', 'indie', 'blues', 'folk', 'soul',
            'funk', 'disco', 'reggae', 'lofi', 'lo-fi', 'dance', 'alternative',
            'r&b', 'rnb', 'edm', 'punk', 'grunge', 'k-pop', 'kpop'
        }

    def parse_query_with_llm(self, query: str) -> Dict[str, Any]:
        """Enhanced LLM parsing"""

        parsing_prompt = f"""Extract structured filters from this music search query.

Query: "{query}"

Available filter types:
- artist: (string) artist or band name - ALWAYS LOWERCASE
- genre: (string) one of: electronic, rock, pop, hip hop, jazz, classical, country, r&b, metal, indie, blues, folk, soul, funk, disco, reggae, lofi, dance, alternative
- energy_min: (int 0-100) for high energy/energetic/intense/pump-up
- energy_max: (int 0-100) for low energy/calm/relaxed/chill
- danceability_min: (int 0-100) for danceable/groovy/dance
- danceability_max: (int 0-100) for not danceable/mellow
- positiveness_min: (int 0-100) for happy/positive/uplifting/joyful/upbeat/cheerful
- positiveness_max: (int 0-100) for sad/dark/melancholic/lonely
- tempo_min: (int) for fast tempo
- tempo_max: (int) for slow tempo
- good_for_exercise: (1) for workout/gym/exercise
- good_for_running: (1) for running/run/jogging/jog
- good_for_party: (1) for party/parties
- good_for_work_study: (1) for work/study/studying/focus
- good_for_relaxation_meditation: (1) for relax/meditation/yoga/chill/sleep
- good_for_driving: (1) for driving/drive/road trip
- good_for_social_gatherings: (1) for wedding/social events
- good_for_morning_routine: (1) for morning/wake up

CRITICAL RULES:
- Artist names MUST be all lowercase
- NEVER use genre names as artist names (jazz, rock, pop, etc. are NOT artists!)
- NEVER use descriptive words like "guitar", "piano" as artist names
- "K-pop" should map to genre: "pop"
- "Alternative rock" should be genre: "alternative"
- "Upbeat" means POSITIVE mood (positiveness_min: 70), NOT energy
- "Heavy bass" means high energy electronic (energy_min: 70, genre: electronic)
- "Fast tempo" should use tempo_min: 120
- "Slow tempo" should use tempo_max: 90
- For artist+genre queries like "whitney houston soul", include BOTH filters
- For instrumental queries like "Guitar Jazz", only use genre filter
- For "I want some Jazz" or "I want some [genre]", ONLY use genre filter, NO artist

Examples:
Query: "Songs by Taylor Swift" → {{"artist": "taylor swift"}}
Query: "I want some Jazz" → {{"genre": "jazz"}}
Query: "I need some funk" → {{"genre": "funk"}}
Query: "K-pop please" → {{"genre": "pop"}}
Query: "Alternative rock songs" → {{"genre": "alternative"}}
Query: "whitney houston soul songs" → {{"artist": "whitney houston", "genre": "soul"}}
Query: "Guitar Jazz Songs" → {{"genre": "jazz"}}
Query: "Some upbeat disco tracks" → {{"genre": "disco", "positiveness_min": 70}}
Query: "Heavy bass music" → {{"genre": "electronic", "energy_min": 70}}
Query: "Driving music" → {{"good_for_driving": 1}}
Query: "wedding music" → {{"good_for_social_gatherings": 1}}
Query: "Fast tempo music" → {{"tempo_min": 120}}
Query: "Slow relaxing songs" → {{"tempo_max": 90, "energy_max": 40}}

Return ONLY valid JSON. No explanations.

Now extract filters:"""

        try:
            response = completion(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a filter extraction system. Return only valid JSON. Follow all rules exactly. Genre names are NEVER artist names."},
                    {"role": "user", "content": parsing_prompt}
                ],
                temperature=0,
                max_tokens=200
            )

            filters_text = response.choices[0].message.content.strip()

            if filters_text.startswith('```'):
                filters_text = filters_text.split('```')[1]
            if filters_text.startswith('json'):
                filters_text = filters_text[4:]

            filters = json.loads(filters_text)

            if 'artist' in filters:
                filters['artist'] = filters['artist'].lower()

            return filters

        except Exception as e:
            print(f"LLM parsing failed: {e}, falling back to rule-based parsing")
            return self.parse_query_rules(query)

    def parse_query_rules(self, query: str) -> Dict[str, Any]:
        """Enhanced fallback rule-based query parsing"""
        filters = {}
        query_lower = query.lower()

        # Genre detection first
        if 'alternative rock' in query_lower or 'alt rock' in query_lower:
            filters['genre'] = 'alternative'
        elif 'k-pop' in query_lower or 'kpop' in query_lower:
            filters['genre'] = 'pop'
        else:
            genres = ['electronic', 'rock', 'pop', 'hip hop', 'jazz', 'classical',
                     'country', 'r&b', 'metal', 'indie', 'blues', 'folk', 'soul',
                     'funk', 'disco', 'reggae', 'lofi', 'lo-fi', 'dance', 'alternative']

            for genre in genres:
                if genre in query_lower:
                    filters['genre'] = genre
                    break

        # Extract artist name (but skip if it's a genre name)
        artist_patterns = [
            r'(?:songs? by|music by|tracks? by|from|play (?:me )?some|give me (?:some)?|need some|want (?:some )?(?:songs by)?)\s+([A-Z][A-Za-z\s&\'\-\.]+?)(?:\s+(?:songs?|music|please|tracks?)|\?|$)',
            r"(?:i love|i like|i heard|i'm in the mood for|eager for)\s+([A-Z][A-Za-z\s&\'\-\.]+?)(?:'?s?)?\s+(?:songs?|music)",
        ]

        for pattern in artist_patterns:
            match = re.search(pattern, query)
            if match:
                artist_name = match.group(1).strip()
                # Check if it's NOT a non-artist word (including genre names)
                if (len(artist_name) > 2 and
                    artist_name.lower() not in self.non_artist_words and
                    not any(word in artist_name.lower() for word in self.non_artist_words)):
                    filters['artist'] = artist_name.lower()
                    break

        # Energy level
        if any(word in query_lower for word in ['high energy', 'energetic', 'intense', 'pump up', 'pump-up']):
            filters['energy_min'] = 70
        elif any(word in query_lower for word in ['low energy', 'calm', 'chill', 'relaxed', 'relaxing']):
            filters['energy_max'] = 40

        # Heavy bass
        if 'heavy bass' in query_lower:
            filters['energy_min'] = 70
            if 'genre' not in filters:
                filters['genre'] = 'electronic'

        # Tempo detection
        if any(phrase in query_lower for phrase in ['fast tempo', 'fast-tempo', 'fast paced', 'fast-paced']):
            filters['tempo_min'] = 120
        elif any(phrase in query_lower for phrase in ['slow tempo', 'slow-tempo', 'slow paced', 'slow-paced']):
            filters['tempo_max'] = 90

        # Danceability
        if any(word in query_lower for word in ['danceable', 'dance music', 'groovy']):
            filters['danceability_min'] = 70

        # Mood/Positiveness (upbeat = positive!)
        if any(word in query_lower for word in ['happy', 'joyful', 'positive', 'uplifting', 'cheerful', 'upbeat']):
            filters['positiveness_min'] = 70
        elif any(word in query_lower for word in ['sad', 'dark', 'melancholic', 'lonely', 'somber']):
            filters['positiveness_max'] = 30

        # ENHANCED ACTIVITY DETECTION
        activity_for_patterns = {
            r'\bfor\s+(?:running|run|jogging|jog)\b': 'good_for_running',
            r'\bfor\s+(?:workout|working out|exercise|gym)\b': 'good_for_exercise',
            r'\bfor\s+(?:study|studying|work|focus|concentration)\b': 'good_for_work_study',
            r'\bfor\s+(?:driving|drive|road trip)\b': 'good_for_driving',
            r'\bfor\s+(?:party|parties)\b': 'good_for_party',
            r'\bfor\s+(?:wedding|social)\b': 'good_for_social_gatherings',
            r'\bfor\s+(?:relax|relaxing|relaxation|meditation|meditate|yoga|chill|sleep|falling asleep)\b': 'good_for_relaxation_meditation',
            r'\bfor\s+(?:morning|wake up)\b': 'good_for_morning_routine',
        }

        activity_detected = False
        for pattern, field_name in activity_for_patterns.items():
            if re.search(pattern, query_lower):
                filters[field_name] = 1
                activity_detected = True
                break

        # If no "for" pattern matched, check standalone activity keywords
        if not activity_detected:
            for activity_key, field_name in self.activity_mappings.items():
                if activity_key in query_lower:
                    filters[field_name] = 1
                    break

        return filters

    def normalize_artist_name(self, artist_name: str) -> str:
        """Normalize artist name to match database format (Title Case)"""
        if not artist_name:
            return artist_name

        # Convert to title case
        normalized = artist_name.title()

        # Handle special cases
        if artist_name.strip() in ['!!!', '...', '---']:
            normalized = artist_name.strip()

        return normalized

    def build_qdrant_filter(self, filters_dict: Dict[str, Any]) -> Filter:
        """Build Qdrant filter from parsed filters"""
        if not filters_dict:
            return None

        must_conditions = []

        # Artist filter - normalize to title case
        if 'artist' in filters_dict:
            artist_normalized = self.normalize_artist_name(filters_dict['artist'])
            must_conditions.append(
                FieldCondition(
                    key="artist",
                    match=MatchValue(value=artist_normalized)
                )
            )

        # Genre filter
        if 'genre' in filters_dict:
            genre = filters_dict['genre']
            # Check if we have variations
            if genre in self.genre_mappings:
                variations = self.genre_mappings[genre]
                if len(variations) > 1:
                    must_conditions.append(
                        FieldCondition(
                            key="genre",
                            match=MatchAny(any=variations)
                        )
                    )
                else:
                    must_conditions.append(
                        FieldCondition(
                            key="genre",
                            match=MatchValue(value=genre)
                        )
                    )
            else:
                must_conditions.append(
                    FieldCondition(
                        key="genre",
                        match=MatchValue(value=genre)
                    )
                )

        # Energy filters
        if 'energy_min' in filters_dict or 'energy_max' in filters_dict:
            must_conditions.append(
                FieldCondition(
                    key="energy",
                    range=Range(
                        gte=filters_dict.get('energy_min'),
                        lte=filters_dict.get('energy_max')
                    )
                )
            )

        # Danceability filters
        if 'danceability_min' in filters_dict or 'danceability_max' in filters_dict:
            must_conditions.append(
                FieldCondition(
                    key="danceability",
                    range=Range(
                        gte=filters_dict.get('danceability_min'),
                        lte=filters_dict.get('danceability_max')
                    )
                )
            )

        # Positiveness filters
        if 'positiveness_min' in filters_dict or 'positiveness_max' in filters_dict:
            must_conditions.append(
                FieldCondition(
                    key="positiveness",
                    range=Range(
                        gte=filters_dict.get('positiveness_min'),
                        lte=filters_dict.get('positiveness_max')
                    )
                )
            )

        # Tempo filters
        if 'tempo_min' in filters_dict or 'tempo_max' in filters_dict:
            must_conditions.append(
                FieldCondition(
                    key="tempo",
                    range=Range(
                        gte=filters_dict.get('tempo_min'),
                        lte=filters_dict.get('tempo_max')
                    )
                )
            )

        # Use case filters (all are now indexed!)
        for key, value in filters_dict.items():
            if key.startswith('good_for_') and value == 1:
                must_conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=1)
                    )
                )

        if must_conditions:
            return Filter(must=must_conditions)

        return None

    def hybrid_search(self, query: str, top_k: int = 10) -> List[Any]:
        """
        Perform hybrid search using query_points() API

        Strategy:
        1. Parse query (LLM or rules-based)
        2. Build metadata filters
        3. Generate query embedding
        4. Search with filters
        5. Apply fuzzy artist matching if needed
        """

        # Parse query to extract filters
        if self.use_llm_parsing:
            try:
                filters_dict = self.parse_query_with_llm(query)
            except Exception as e:
                print(f"LLM parsing error: {e}, using rule-based")
                filters_dict = self.parse_query_rules(query)
        else:
            filters_dict = self.parse_query_rules(query)

        print(f"Detected filters: {filters_dict}")

        # Build Qdrant filter
        query_filter = self.build_qdrant_filter(filters_dict)

        # Generate query embedding
        query_embedding = self.model.encode(query, normalize_embeddings=True).tolist()

        # Determine search limit (fetch more for artist queries for fuzzy matching)
        has_artist = 'artist' in filters_dict
        search_limit = max(top_k * 10, 100) if has_artist else top_k

        # Perform vector search using query_points()
        try:
            search_results = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=query_filter,
                limit=search_limit,
                with_payload=True
            ).points

        except Exception as e:
            print(f"Search error: {e}")
            # Fallback without filter
            try:
                search_results = self.qdrant_client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    limit=top_k,
                    with_payload=True
                ).points
            except Exception as e2:
                print(f"Fallback search also failed: {e2}")
                return []

        # Post-processing: fuzzy artist matching
        if has_artist and search_results:
            artist_lower = filters_dict['artist'].lower()
            scored_results = []

            for result in search_results:
                score = result.score
                result_artist = result.payload.get('artist', '').lower()

                # Calculate artist similarity
                if result_artist == artist_lower:
                    score += 0.5  # Exact match
                elif artist_lower in result_artist or result_artist in artist_lower:
                    score += 0.3  # Partial match
                else:
                    # Word overlap
                    artist_words = set(artist_lower.split())
                    result_words = set(result_artist.split())
                    overlap = len(artist_words & result_words)
                    if overlap > 0:
                        score += 0.2 * (overlap / max(len(artist_words), 1))

                scored_results.append((score, result))

            # Re-rank by adjusted scores
            scored_results.sort(key=lambda x: x[0], reverse=True)
            search_results = [result for _, result in scored_results[:top_k]]
        else:
            search_results = search_results[:top_k]

        return search_results

print("\n" + "="*70)
print("Initializing Search Systems...")
print("="*70)

try:
    # Initialize simple cosine search
    simple_searcher = SimpleCosineSearch(
        qdrant_client=qdrant_client,
        collection_name=collection_name,
        model=model
    )

    def simple_search(query: str, top_k: int = 10):
        """Convenience function for simple cosine similarity search"""
        return simple_searcher.search(query, top_k)

    print("Simple cosine search initialized")

    # Initialize hybrid search with LLM parsing enabled by default
    hybrid_searcher = HybridMusicSearch(
        qdrant_client=qdrant_client,
        collection_name=collection_name,
        model=model,
        use_llm_parsing=True  # Set to False to disable LLM parsing
    )

    def hybrid_search(query: str, top_k: int = 10):
        """Convenience function for hybrid search"""
        return hybrid_searcher.hybrid_search(query, top_k)

    print("Hybrid search initialized (LLM parsing: ENABLED)")

    print("\nBoth search systems ready!")

except Exception as e:
    print(f"Error initializing search systems: {e}")
    print("Make sure you have:")
    print("  1. Connected to Qdrant (qdrant_client)")
    print("  2. Created collection (collection_name)")
    print("  3. Loaded model (model)")
    print("  4. Set up LiteLLM for LLM parsing")
    raise

print("="*70)

# Choose which search method to test
TEST_MODE = 'hybrid'  # Options: 'simple', 'hybrid', 'both', 'none'

test_queries = [
    "Song by Lady GaGa",
    "lofi relaxing songs for study",
    "I want some Jazz",
    "Any songs by Adele",
    "Some Song for Running",
    "Any joyful hip hop you would recommend",
    "I like Allman Brothers Band's songs",
    "whitney houston soul songs",
    "I need some heavy metal today",
    "Give me Beyoncé music",
    "I heard Aretha Franklin's songs are great",
    "I love Coldplay songs",
    "I'm in the mood for country",
    "I want electronic songs for driving at night",
    "Could you recommend some electronic pieces",
    "I want reggae vibes",
    "Play me some metal",
    "I want some song that good for playing in wedding",
    "I need some funk",
    "play me some dance music",
    "Energetic pump-up music",
    "Driving music for a road trip",
    "I want some songs by Rihanna",
    "Eager for some Alternative rock songs",
    "Yoga and meditation tracks",
    "Any country music you would recommend",
    "Music to fall asleep to",
    "Music with heavy bass",
    "Fast tempo music",
    "I want some sad soul music",
    "I'm in the mood for some Post Malone",
    "Very danceable tracks",
    "Tracks with lots of talking/rap",
    "Guitar Jazz Songs",
    "Songs for when you're feeling lonely",
    "John Coltrane Jazz Music",
    "Some K-pop please",
    "Give me some The Beatles",
    "Need some Travis Scott Songs",
    "Low Energy Blues Songs",
    "Give me some song that written in 1980s",
    "Songs by Taylor Swift",
    "Play some tracks from The Weeknd",
    "Songs from Justin Bieber please",
    "Some classic rock songs please",
    "I want some classical pieces",
    "Some folk songs",
    "Some upbeat disco tracks",
    "I want songs by Billie Eilish"
]

if TEST_MODE == 'simple':
    print("\nTesting SIMPLE COSINE SEARCH...")
    print("="*70)

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-"*70)

        try:
            results = simple_search(query, top_k=3)

            if results:
                for i, result in enumerate(results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    energy = result.payload.get('energy', 'N/A')
                    danceability = result.payload.get('danceability', 'N/A')
                    score = result.score

                    print(f"{i}. {song} by {artist}")
                    print(f"   Genre: {genre} | Energy: {energy} | Danceability: {danceability}")
                    print(f"   Relevance: {score:.3f}")
            else:
                print("   No results found")

        except Exception as e:
            print(f"   Error: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print("Simple cosine search testing complete!")
    print("="*70)

elif TEST_MODE == 'hybrid':
    print("\nTesting HYBRID SEARCH...")
    print("="*70)

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-"*70)

        try:
            results = hybrid_search(query, top_k=3)

            if results:
                for i, result in enumerate(results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    energy = result.payload.get('energy', 'N/A')
                    danceability = result.payload.get('danceability', 'N/A')
                    score = result.score

                    print(f"{i}. {song} by {artist}")
                    print(f"   Genre: {genre} | Energy: {energy} | Danceability: {danceability}")
                    print(f"   Relevance: {score:.3f}")
            else:
                print("   No results found")

        except Exception as e:
            print(f"   Error: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print("Hybrid search testing complete!")
    print("="*70)

elif TEST_MODE == 'both':
    print("\nTesting BOTH SEARCH METHODS (Side-by-Side Comparison)...")
    print("="*70)

    # Test on a subset of queries for comparison
    comparison_queries = test_queries[:10]  # Test first 10 queries

    for query in comparison_queries:
        print(f"\n{'='*70}")
        print(f"Query: '{query}'")
        print('='*70)

        # SIMPLE SEARCH
        print("\n[SIMPLE COSINE SEARCH]")
        print("-"*70)
        try:
            simple_results = simple_search(query, top_k=3)

            if simple_results:
                for i, result in enumerate(simple_results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    score = result.score

                    print(f"{i}. {song} by {artist} | {genre} | Score: {score:.3f}")
            else:
                print("   No results found")
        except Exception as e:
            print(f"   Error: {str(e)}")

        # HYBRID SEARCH
        print("\n[HYBRID SEARCH]")
        print("-"*70)
        try:
            hybrid_results = hybrid_search(query, top_k=3)

            if hybrid_results:
                for i, result in enumerate(hybrid_results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    score = result.score

                    print(f"{i}. {song} by {artist} | {genre} | Score: {score:.3f}")
            else:
                print("   No results found")
        except Exception as e:
            print(f"   Error: {str(e)}")

        print()

    print("="*70)
    print("Side-by-side comparison complete!")
    print("="*70)

elif TEST_MODE == 'none':
    print("\nSkipping search testing (TEST_MODE='none')")
    print("="*70)

else:
    print(f"\nInvalid TEST_MODE: '{TEST_MODE}'")
    print("Valid options: 'simple', 'hybrid', 'both', 'none'")

# Choose which search method to test
TEST_MODE = 'hybrid'  # Options: 'simple', 'hybrid', 'both', 'none'

test_queries = [
    "Any joyful hip hop you would recommend",
    "Whitney houston soul songs"
]

if TEST_MODE == 'simple':
    print("\nTesting SIMPLE COSINE SEARCH...")
    print("="*70)

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-"*70)

        try:
            results = simple_search(query, top_k=3)

            if results:
                for i, result in enumerate(results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    energy = result.payload.get('energy', 'N/A')
                    danceability = result.payload.get('danceability', 'N/A')
                    score = result.score

                    print(f"{i}. {song} by {artist}")
                    print(f"   Genre: {genre} | Energy: {energy} | Danceability: {danceability}")
                    print(f"   Relevance: {score:.3f}")
            else:
                print("   No results found")

        except Exception as e:
            print(f"   Error: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print("Simple cosine search testing complete!")
    print("="*70)

elif TEST_MODE == 'hybrid':
    print("\nTesting HYBRID SEARCH...")
    print("="*70)

    for query in test_queries:
        print(f"\nQuery: '{query}'")
        print("-"*70)

        try:
            results = hybrid_search(query, top_k=3)

            if results:
                for i, result in enumerate(results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    energy = result.payload.get('energy', 'N/A')
                    danceability = result.payload.get('danceability', 'N/A')
                    score = result.score

                    print(f"{i}. {song} by {artist}")
                    print(f"   Genre: {genre} | Energy: {energy} | Danceability: {danceability}")
                    print(f"   Relevance: {score:.3f}")
            else:
                print("   No results found")

        except Exception as e:
            print(f"   Error: {str(e)}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print("Hybrid search testing complete!")
    print("="*70)

elif TEST_MODE == 'both':
    print("\nTesting BOTH SEARCH METHODS (Side-by-Side Comparison)...")
    print("="*70)

    # Test on a subset of queries for comparison
    comparison_queries = test_queries[:10]  # Test first 10 queries

    for query in comparison_queries:
        print(f"\n{'='*70}")
        print(f"Query: '{query}'")
        print('='*70)

        # SIMPLE SEARCH
        print("\n[SIMPLE COSINE SEARCH]")
        print("-"*70)
        try:
            simple_results = simple_search(query, top_k=3)

            if simple_results:
                for i, result in enumerate(simple_results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    score = result.score

                    print(f"{i}. {song} by {artist} | {genre} | Score: {score:.3f}")
            else:
                print("   No results found")
        except Exception as e:
            print(f"   Error: {str(e)}")

        # HYBRID SEARCH
        print("\n[HYBRID SEARCH]")
        print("-"*70)
        try:
            hybrid_results = hybrid_search(query, top_k=3)

            if hybrid_results:
                for i, result in enumerate(hybrid_results, 1):
                    song = result.payload.get('song', 'Unknown')
                    artist = result.payload.get('artist', 'Unknown')
                    genre = result.payload.get('genre', 'Unknown')
                    score = result.score

                    print(f"{i}. {song} by {artist} | {genre} | Score: {score:.3f}")
            else:
                print("   No results found")
        except Exception as e:
            print(f"   Error: {str(e)}")

        print()

    print("="*70)
    print("Side-by-side comparison complete!")
    print("="*70)

elif TEST_MODE == 'none':
    print("\nSkipping search testing (TEST_MODE='none')")
    print("="*70)

else:
    print(f"\nInvalid TEST_MODE: '{TEST_MODE}'")
    print("Valid options: 'simple', 'hybrid', 'both', 'none'")

from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType
import time

# Reconnect with longer timeout
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=300  # 5 minutes timeout
)

collection_name = "music_recommendations"

# Add indexes to existing collection one at a time with retries
fields_to_index = [
    ("genre", PayloadSchemaType.KEYWORD),
    ("artist", PayloadSchemaType.KEYWORD),
    ("energy", PayloadSchemaType.INTEGER),
    ("danceability", PayloadSchemaType.INTEGER),
    ("positiveness", PayloadSchemaType.INTEGER),
    ("good_for_running", PayloadSchemaType.INTEGER),
    ("good_for_work_study", PayloadSchemaType.INTEGER),
]

for field, schema in fields_to_index:
    for attempt in range(3):  # 3 retries
        try:
            qdrant_client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=schema,
                wait=True  # Wait for indexing to complete
            )
            print(f"✓ Index created for '{field}'")
            break
        except Exception as e:
            if attempt < 2:
                print(f"  Attempt {attempt + 1} failed for '{field}', retrying in 10s...")
                time.sleep(10)
            else:
                print(f"✗ Failed to create index for '{field}': {e}")

from qdrant_client.models import PayloadSchemaType

# Load Qdrant credentials from Colab secrets
QDRANT_URL = userdata.get("QDRANT_URL")
QDRANT_API_KEY = userdata.get("QDRANT_API_KEY")

# Connect to Qdrant
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

collection_name = "music_recommendations"
vector_size = embeddings.shape[1]

# Check if collection exists and skip if it does
if qdrant_client.collection_exists(collection_name):
    print(f"Collection '{collection_name}' already exists. Skipping creation.")
else:
    # Create the collection
    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )
    print(f"Collection '{collection_name}' created with vector size {vector_size}.")

    # Create payload indexes for filterable fields
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="genre",
        field_schema=PayloadSchemaType.KEYWORD
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="artist",
        field_schema=PayloadSchemaType.KEYWORD
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="energy",
        field_schema=PayloadSchemaType.INTEGER
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="danceability",
        field_schema=PayloadSchemaType.INTEGER
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="positiveness",
        field_schema=PayloadSchemaType.INTEGER
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="good_for_running",
        field_schema=PayloadSchemaType.INTEGER
    )
    qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="good_for_work_study",
        field_schema=PayloadSchemaType.INTEGER
    )
    print("Payload indexes created for filtering.")

collection_info = qdrant_client.get_collection(collection_name)

print("\nCurrent Payload Schema:")
print("=" * 70)

if collection_info.payload_schema:
    for field_name, field_info in collection_info.payload_schema.items():
        print(f"Field: {field_name}")
        print(f"  Type: {field_info}")
        print()
else:
    print("No indexes found!")

# ## GPT Response Generation

def generate_conversational_response(query, search_results):
    """Enhanced response generation with all metadata"""
    songs_info = []
    for i, result in enumerate(search_results, 1):
        song_data = {
            'rank': i,
            'song': result.payload.get('song', 'Unknown'),
            'artist': result.payload.get('artist', 'Unknown'),
            'genre': result.payload.get('genre', 'Unknown'),
            'lyrics_excerpt': result.payload.get('text', '')[:300],
            'energy': result.payload.get('energy', 'N/A'),
            'danceability': result.payload.get('danceability', 'N/A'),
            'positiveness': result.payload.get('positiveness', 'N/A'),
            'tempo': result.payload.get('tempo', 'N/A'),
            'emotion': result.payload.get('emotion', 'N/A'),
            'similarity_score': f"{result.score:.3f}"
        }
        songs_info.append(song_data)

    prompt = f"""You are Cadence, a knowledgeable and friendly music recommendation assistant.

User Query: "{query}"

Based on the user's request, I've found these songs that match their criteria:

{json.dumps(songs_info, indent=2)}

Your task:
1. Provide a warm, conversational recommendation focusing on the top 3 songs
2. Explain WHY these songs match the user's request (reference lyrics themes, energy, mood, danceability, tempo)
3. Mention specific lyrical themes or musical qualities that make them suitable
4. Keep the tone friendly and personable
5. Optionally ask a follow-up question to refine the recommendation

IMPORTANT:
- Base your response ONLY on the metadata provided
- Do NOT use markdown formatting (no ** for bold, no * for italic)
- Write in plain text only
"""

    response = completion(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are Cadence, a music recommendation assistant with deep knowledge of music and lyrics. You're conversational, warm, and insightful. Always respond in plain text without any markdown formatting."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=500
    )

    # Clean up any markdown formatting that might slip through
    text = response.choices[0].message.content

    # Remove bold (**text**)
    text = text.replace('**', '')

    # Remove italic (*text* or _text_)
    text = text.replace('*', '')
    text = text.replace('_', '')

    return text

test_query = "Find me upbeat pop songs for a morning workout"

print("\n" + "="*70)
print(f"Testing response generation for: '{test_query}'")
print("="*70)

# Actually search for the test query
test_results = hybrid_search(test_query, top_k=5)

# Generate response with the correct results
test_response = generate_conversational_response(test_query, test_results)

print("\nCadence's Response:")
print("="*60)
print(test_response)
print("="*60)

# Show what songs were actually retrieved
print("\nRetrieved Songs:")
for i, result in enumerate(test_results, 1):
        song = result.payload.get('song', 'Unknown')
        artist = result.payload.get('artist', 'Unknown')
        genre = result.payload.get('genre', 'Unknown')
        score = result.score
        print(f"{i}. {song} by {artist} ({genre}) - Score: {score:.3f}")

# ## Chatbot Implementation

class CadenceMusicChatbot:
    def __init__(self, qdrant_client, collection_name, model, search_mode='hybrid'):
        """
        Initialize Cadence chatbot

        Args:
            qdrant_client: Qdrant client instance
            collection_name: Name of the collection
            model: Sentence transformer model
            search_mode: 'simple' for cosine similarity, 'hybrid' for advanced search
        """
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name
        self.model = model
        self.search_mode = search_mode
        self.conversation_history = []

        # Initialize both searchers
        self.simple_searcher = simple_searcher
        self.hybrid_searcher = hybrid_searcher

    def set_search_mode(self, mode: str):
        """Switch between simple and hybrid search modes"""
        if mode not in ['simple', 'hybrid']:
            print(f"Invalid mode '{mode}'. Use 'simple' or 'hybrid'")
            return

        self.search_mode = mode
        print(f"Search mode changed to: {mode}")

    def chat(self, user_query, top_k=5):
        print(f"User: {user_query}")
        print(f"Searching (mode: {self.search_mode})...")

        # Use the appropriate search method based on mode
        if self.search_mode == 'simple':
            search_results = simple_search(user_query, top_k=top_k)
        else:
            search_results = hybrid_search(user_query, top_k=top_k)

        if not search_results:
            return "I couldn't find any songs matching your criteria. Could you try rephrasing your request?"

        response = generate_conversational_response(user_query, search_results)

        self.conversation_history.append({
            'user': user_query,
            'assistant': response,
            'search_mode': self.search_mode,
            'retrieved_songs': [{
                'song': r.payload['song'],
                'artist': r.payload['artist'],
                'score': r.score
            } for r in search_results]
        })

        return response

    def chat_loop(self):
        print("="*60)
        print("Welcome to Cadence - Your AI Music Companion")
        print("="*60)
        print(f"\nCurrent search mode: {self.search_mode.upper()}")
        print("\nI can help you discover music based on:")
        print("  - Genre, mood, and energy level")
        print("  - Lyrical themes and emotions")
        print("  - Activities (workout, driving, relaxing, etc.)")
        print("  - Tempo and danceability")
        print("\nSpecial commands:")
        print("  - Type '/simple' to switch to simple cosine search")
        print("  - Type '/hybrid' to switch to hybrid search")
        print("  - Type 'exit' or 'quit' to end the conversation")
        print("\n" + "="*60 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()

                if user_input.lower() in ['exit', 'quit', 'bye']:
                    print("\nThanks for chatting! Enjoy your music!\n")
                    break

                # Handle mode switching commands
                if user_input.lower() == '/simple':
                    self.set_search_mode('simple')
                    continue
                elif user_input.lower() == '/hybrid':
                    self.set_search_mode('hybrid')
                    continue

                if not user_input:
                    continue

                response = self.chat(user_input)
                print(f"\nCadence: {response}\n")
                print("-" * 60 + "\n")

            except KeyboardInterrupt:
                print("\n\nThanks for chatting! Enjoy your music!\n")
                break
            except Exception as e:
                print(f"\nAn error occurred: {str(e)}\n")
                continue

cadence = CadenceMusicChatbot(
    qdrant_client,
    collection_name,
    model,
    search_mode='hybrid'
)

print("\n" + "="*60)
print("Cadence is ready!")
print(f"Current search mode: {cadence.search_mode.upper()}")
print("="*60)

# ## Launch Chatbot

cadence.chat_loop()

# ## Test with Sample Queries

test_queries = [
    "I'm going for a night drive tonight and need some music. I like electronic, but I want the lyrics to be kind of sad or thought-provoking.",
    "Find me upbeat pop songs for a morning workout",
    "I need calming music with meaningful lyrics for studying",
    "What are some high-energy rock songs about overcoming challenges?"
]

print("="*60)
print("Testing Cadence with Sample Queries")
print("="*60)

for i, query in enumerate(test_queries, 1):
    print(f"\n{'='*60}")
    print(f"TEST {i}/{len(test_queries)}")
    print(f"{'='*60}")

    response = cadence.chat(query, top_k=3)
    print(f"\nCadence: {response}")
    print("-" * 60)

print("\nTesting complete")

# ## Save Conversation History

if cadence.conversation_history:
    with open('cadence_conversations.json', 'w') as f:
        json.dump(cadence.conversation_history, f, indent=2)
    print("Conversation history saved to 'cadence_conversations.json'")

model_info = {
    'model_name': str(model),
    'collection_name': collection_name,
    'total_songs': len(df_subset),
    'embedding_dimension': vector_size,
    'fine_tuned': has_similar_songs and len(training_examples) > 100
}

with open('cadence_model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)
print("Model info saved to 'cadence_model_info.json'")