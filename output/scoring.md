# Cadence: Evaluation Methodology

This document describes the evaluation methodology for the **simple baseline**,  **strong baseline**, and further **extension** implementations of Cadence, a conversational music recommendation system.

The evaluation focuses on *retrieval quality* assessment through manual human annotation, based on a fixed set of 50 natural-language test queries and the top-3 song recommendations returned by each baseline. The complete annotated results are provided in the accompanying file `CIS5300-TestQueriesEvaluation`.

---

## Important Note on Gold Labels

**Gold labels are not achievable in this evaluation setup.** Unlike traditional NLP tasks with definitive correct answers, music recommendation is inherently subjective and open-ended. Our human annotations evaluate *factuality* and *relevance*—whether a recommended song reasonably satisfies the query constraints (artist, genre, mood, etc.).

For any given query, there may be an **enormous number of valid song recommendations** in the dataset that would satisfy the criteria. For example:
- A query like "upbeat pop songs" could be appropriately answered by hundreds or thousands of tracks
- "Songs by Taylor Swift" has dozens of valid responses in a typical music corpus
- Mood-based queries like "relaxing music for studying" have no single correct answer

Therefore, this evaluation measures whether the system returns *acceptable* recommendations, not whether it matches a predefined gold standard. A perfect score indicates that all recommendations are factually appropriate and relevant—not that they match specific predetermined songs.

---

## 1. Test Query Construction

A test set of **50 queries** was constructed to cover a range of representative user intents where a well-functioning system should perform reliably:

**Artist-specific queries:**
- "Song by Lady Gaga"
- "I want some songs by Rihanna"

**Genre-specific queries:**
- "I want some Jazz"
- "I need some heavy metal today"

**Mood/activity-based queries:**
- "lofi relaxing songs for study"
- "Some upbeat disco tracks"
- "I want electronic songs for driving at night"

For each query, the system returns **top-3 song recommendations** with:
1. Song title
2. Artist name(s)
3. Genre (or high-level style)

These correspond to the *Answer Song Name*, *Answer Song Artist(s)*, and *Answer Song Genre* columns in the evaluation spreadsheet.

Both the **simple baseline** and **strong baseline** were evaluated on the identical set of 50 queries.

---

## 2. Per-Query Scoring: Factuality (0–3)

For each query-baseline pair, the three returned songs are evaluated manually.

A **factuality score** $F(q) \in \{0, 1, 2, 3\}$ is assigned for each query $q$, defined as:

> The number of recommended songs (out of 3) that are *factually appropriate* for the query.

A recommended song is considered **factually appropriate** if it satisfies the following criteria:

- **Artist matching**: For artist-specific queries (e.g., "Songs by Taylor Swift"), the track must be performed by the requested artist.
- **Genre alignment**: The song fits the requested genre (jazz, metal, reggae, classical, etc.) or stylistic category.
- **Contextual appropriateness**: For mood/activity queries, the song is reasonably suitable given established conventions (e.g., low-energy songs for sleep, high-energy songs for running).
- **Absence of contradictions**: No obvious mismatches exist (e.g., recommending K-pop for a metal query, or returning a non-Rihanna track for a "Rihanna songs" query).

An optional **Explanation** is recorded when the score is less than 3, documenting the rationale for any deductions. This appears in the *Explanation (if needed)* column.

**Score interpretation:**
- $F(q) = 3$: All 3 songs are appropriate matches
- $F(q) = 2$: 2 appropriate matches, 1 inappropriate
- $F(q) = 1$: Only 1 of 3 recommendations is acceptable
- $F(q) = 0$: None of the 3 recommendations are appropriate

---

## 3. Aggregate Metric

The aggregate performance metric is the **average normalized score** expressed as a percentage:

$$\text{Score} = \frac{\sum_{q \in Q} F(q)}{150} \times 100\%$$

where 150 = 50 queries × 3 maximum points per query.

This metric represents the **average fraction of factually correct songs in the top-3 list**.

### Experimental Results

Based on manual annotation:

**Simple Baseline:**
- Average normalized score: **60.67%**
- Interpretation: Approximately 1.82 of the top-3 songs per query are appropriate matches ($0.6067 \times 3 \approx 1.82$)

**Strong Baseline:**
- Average normalized score: **96.67%**
- Interpretation: Approximately 2.90 of the top-3 songs per query are appropriate matches ($0.9667 \times 3 \approx 2.90$)

The strong baseline demonstrates substantially superior performance in matching artists, genres, and high-level user intents. This advantage is particularly pronounced for:
- Artist-specific queries (e.g., "songs by Rihanna", "Coldplay songs")
- Activity/mood queries (e.g., "music to fall asleep to", "energetic pump-up music")

---

## 4. Manual Evaluation Procedure

The evaluation employs a **human-in-the-loop** annotation protocol:

1. **System execution**: Run the baseline system on the 50 test queries and record the top-3 song recommendations for each query.

2. **Result compilation**: Transfer results into a structured spreadsheet with columns:
   - `query_id`, `Query_text`
   - `Answer Song Name 1..3`
   - `Answer Song Artist(s) 1..3`
   - `Answer Song Genre 1..3`

3. **Human annotation**: For each query, an annotator evaluates the 3 recommended songs using:
   - Spotify dataset metadata
   - External knowledge (for mainstream artists and genres)
   - Query semantic interpretation

4. **Score assignment**: The annotator assigns $F(q) \in \{0,1,2,3\}$ and provides explanatory notes when appropriate.

5. **Aggregation**: Compute the average normalized score across all queries using the provided scoring script (`code/score.py`):
   ```bash
   python code/score.py path/to/annotated_results.csv --column "Factuality (0-3)"
   ```

---

## References

This evaluation methodology draws upon established practices in information retrieval and recommender systems research:

1. **Schedl, M., Zamani, H., Chen, C.-W., Deldjoo, Y., & Elahi, M. (2018).** Current challenges and visions in music recommender systems research. *International Journal of Multimedia Information Retrieval*, 7(2), 95-116.
   - Discusses user-centric evaluation strategies and the importance of human evaluation in music recommender systems.

2. **Zamani, H., Schedl, M., Lamere, P., & Chen, C.-W. (2019).** An analysis of approaches taken in the ACM RecSys Challenge 2018 for automatic music playlist continuation. *ACM Transactions on Intelligent Systems and Technology*, 10(5), Article 57.
   - Establishes evaluation frameworks including R-precision, NDCG, and user-centric metrics for music recommendation tasks.

3. **Deldjoo, Y., et al. (2025).** Toward holistic evaluation of recommender systems powered by generative models. *Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '25)*.
   - Proposes comprehensive evaluation approaches for generative recommender systems including factuality metrics and relevance assessment.
