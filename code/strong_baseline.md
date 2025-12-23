# Strong Baseline: Instruction-Tuned GPT-4o-mini with Web Search

## Overview

This module implements a strong baseline for music recommendation using an instruction-tuned large language model (LLM) augmented with web search capabilities. The system leverages GPT-4o-mini's world knowledge and real-time information retrieval to generate contextually appropriate music recommendations.

## Method Description

The strong baseline employs an instruction-tuned GPT-4o-mini model configured as a music recommendation assistant. The model is equipped with a web search tool and prompted with few-shot examples to:

1. Parse natural language user queries describing music preferences
2. Retrieve relevant candidate songs via web search
3. Return exactly three recommended tracks with structured metadata

This architecture simulates the behavior of a Retrieval-Augmented Generation (RAG) system, where an LLM orchestrates retrieval over external knowledge sources and produces structured recommendations.

### Output Format

Each recommendation includes:
- **Song Name**: The title of the recommended track
- **Artist(s)**: Primary and featured artists (comma-separated)
- **Genre**: Coarse genre label (e.g., "Alternative Rock", "Disco / Pop")

## Requirements

### Dependencies

```bash
pip install pandas numpy scikit-learn openai requests
```

### API Configuration

An OpenAI API key is required. Set up your credentials:

```python
from openai import OpenAI

OPENAI_API_KEY = "your-api-key-here"
client = OpenAI(api_key=OPENAI_API_KEY)
```

## Step-by-Step Usage Instructions

### Step 1: Install Dependencies

```bash
pip install pandas numpy scikit-learn openai requests
```

### Step 2: Configure API Credentials

```python
from openai import OpenAI

OPENAI_API_KEY = "your-api-key-here"  # Replace with your actual API key
client = OpenAI(api_key=OPENAI_API_KEY)
```

### Step 3: Define the Few-Shot Prompt

The system uses a structured few-shot prompt to guide the model's output format:

```python
FEW_SHOTS = """
You are a music search assistant.

You MUST ALWAYS answer with exactly 3 lines, each in the format:
Song Name | Artist(s) | Genre(s)

Rules:
- If a song has multiple artists, list them comma-separated.
- If a song has multiple genres, list them dash-separated.
- Do NOT include numbering or bullet points.
- Do NOT add explanations or extra text.
- Output ONLY the 3 result lines.

Below are examples:

Query: Song by Lady Gaga
Response:
Bad Romance | Lady Gaga | Pop / Dance-Pop
Shallow | Lady Gaga, Bradley Cooper | Soundtrack
Poker Face | Lady Gaga | Pop / Electro-Pop

Query: Song by Drake
Response:
God's Plan | Drake | Hip-Hop / R&B
Hotline Bling | Drake | Hip-Hop / R&B
One Dance | Drake, WizKid, Kyla | Hip-Hop

Your task: Given a new Query, return exactly 3 songs following the same format.
"""
```

### Step 4: Implement the Query Function

```python
def ask_music_model(query):
    full_prompt = FEW_SHOTS + f"\nQuery: {query}\nResponse:"

    resp = client.responses.create(
        model="gpt-4o-mini",
        input=full_prompt,
        tools=[{"type": "web_search_preview"}],
    )

    return resp.output_text
```

### Step 5: Query the System

```python
result = ask_music_model("I want songs by Billie Eilish")
print(result)
```

**Expected Output:**
```
bad guy | Billie Eilish | Pop / Electro-Pop
Lovely | Billie Eilish, Khalid | Pop / Alternative
Ocean Eyes | Billie Eilish | Pop / Indie Pop
```

## Reproducing Results

To reproduce the evaluation results:

```bash
# 1. Navigate to the code directory
cd code/

# 2. Run the strong baseline script
python strong_baseline.py
```

Alternatively, in Google Colab or Jupyter:

1. Copy the code from `strong_baseline.py`
2. Replace `OPENAI_API_KEY` with your actual API key
3. Execute the cells sequentially

## Experimental Setup

### Test Dataset

A test set of **50 natural language queries** was manually constructed, covering several categories:

**Artist-specific queries:**
- "Song by Lady GaGa"
- "Songs by Taylor Swift"
- "I want songs by Billie Eilish"

**Genre/style-specific queries:**
- "I want some Jazz"
- "I need some funk"
- "Some K-pop please"

**Mood/activity/scenario queries:**
- "Music to fall asleep to"
- "Some Song for Running"
- "Songs for when you're feeling lonely"
- "I want electronic songs for driving at night"

For each query, the strong baseline outputs exactly three recommendations (50 queries × 3 songs = 150 recommended tracks total).

## Evaluation Metric: Factuality@3

The evaluation focuses on whether recommended songs factually satisfy the user's request with respect to artist, genre, and usage scenario.

### Formal Definition

For each query $q$, let the system output three tracks:

$$R_q = \{ r_{q,1}, r_{q,2}, r_{q,3} \}$$

Define the indicator function:

$$\mathbf{1}(r_{q,i} \text{ is compatible with query } q) = \begin{cases} 1 & \text{if the track satisfies the query intent} \\ 0 & \text{otherwise} \end{cases}$$

The **per-query factuality score** is:

$$\text{Factuality}(q) = \sum_{i=1}^{3} \mathbf{1}(r_{q,i} \text{ is compatible with } q) \in \{0,1,2,3\}$$

The **normalized factuality score** is:

$$\text{Factuality\_norm}(q) = \frac{\text{Factuality}(q)}{3}$$

The **overall system score** is the macro-average across all queries:

$$\text{Factuality\_avg} = \frac{1}{|Q|} \sum_{q \in Q} \text{Factuality\_norm}(q)$$

### Annotation Guidelines

A recommended track is considered **compatible with the query** if:

- **Artist-specific queries**: The primary artist matches the requested artist
- **Genre/style-specific queries**: The track's genre falls within the requested category (minor sub-genre variation permitted)
- **Mood/activity/scenario queries**: The track is contextually appropriate for the described scenario

Tracks that only loosely match the query (e.g., tempo inappropriate for the activity, genre mismatch) are judged as incompatible.

## Results

### Quantitative Performance

| Metric | Value |
|--------|-------|
| Total queries | 50 |
| Total recommendations | 150 |
| Factual recommendations | 145 |
| Average per-query factuality | 2.9 / 3.0 |
| **Normalized Factuality Score** | **96.67%** |

### Error Analysis

Only four queries received less than the maximum score:

| Query | Score | Analysis |
|-------|-------|----------|
| "lofi relaxing songs for study" | 2/3 | One track was synthwave/chillwave rather than strict lofi hip-hop |
| "Some Song for Running" | 2/3 | "Make You Feel My Love" (slow ballad) unsuitable for running |
| "I want some sad soul music" | 2/3 | One track's genre alignment with "sad soul" was weak |
| "Guitar Jazz Songs" | 1/3 | "Take Five" and "Freddie Freeloader" are piano/trumpet-led, not guitar-centric |

### Discussion

The experimental results demonstrate that an instruction-tuned, web-search-augmented GPT-4o-mini system achieves strong performance on the music recommendation task:

- **High factual accuracy**: 96.67% of recommendations correctly satisfy user intent
- **Robust query handling**: The system effectively processes artist-specific, genre-specific, and contextual queries
- **Interpretable failures**: Errors occur primarily in semantically ambiguous cases involving:
  - Nuanced genre interpretations (e.g., "lofi" vs. broader chill electronic)
  - Activity suitability judgments (e.g., tempo requirements for running)
  - Fine-grained sub-categories (e.g., "guitar jazz" vs. general jazz)

These results establish a strong reference point for comparing more sophisticated retrieval-augmented systems.

## References

- Brown, T. B., et al. (2020). Language models are few-shot learners. *Advances in Neural Information Processing Systems*, 33, 1877-1901.
- OpenAI. (2024). GPT-4o-mini Model Card. https://platform.openai.com/docs/models
- Lewis, P., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, 33, 9459-9474.
