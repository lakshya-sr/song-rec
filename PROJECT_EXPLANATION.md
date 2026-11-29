# Comprehensive Project Documentation: Hybrid Song Recommendation System

---

## 1. Executive Summary & Problem Formulation

Music streaming platforms manage catalogs containing tens of millions of tracks. Finding songs tailored to a user's taste poses a fundamental unsupervised information retrieval and machine learning challenge:

> **The Recommendation Problem:** Given a seed track that a user enjoys, how can the system accurately surface similar, relevant, and cohesive recommendations?

Pure content-based systems that rely exclusively on acoustic metadata (tempo, energy, acousticness) often fail to capture human curation context: two songs may have identical acoustic properties yet belong to completely different cultural, genre, or mood spaces.

This project designs, evaluates, and deploys a **Production-Ready Hybrid Recommender System** that combines:
1. **Acoustic Content Embeddings:** Principal Component Analysis (PCA) over 12 engineered and normalized Spotify audio features.
2. **Collaborative Preference Embeddings:** Truncated Singular Value Decomposition (SVD) over real user playlist co-occurrences from the Spotify Million Playlist Dataset (MPD).
3. **Late-Fusion Unit-Normalized Retrieval Space:** A weighted hybrid vector representation that supports graceful fallback (cold-start mitigation) and deterministic top-$k$ nearest-neighbor retrieval.

---

## 2. High-Level Architecture & End-to-End Pipeline

```
+-----------------------------------------------------------------------------------+
|                                  DATA INGESTION                                   |
|   1. dataset.csv (114,000 Tracks, 114 Genres, Spotify Audio Features)              |
|   2. mpd.slice.0-999.json (1,000 Human-Curated Spotify Playlists, 67,503 Tracks)  |
+------------------------------------------+----------------------------------------+
                                           |
                                           v
+-----------------------------------------------------------------------------------+
|                        DATA CLEANING & FEATURE ENGINEERING                        |
|   - Deduplication: Aggregate multi-genre tags into sets, keep unique track_ids     |
|   - Feature Engineering: duration_min = ms / 60000; rhythmic_drive = dance * energy |
|   - Preprocessing Pipeline: SimpleImputer(median) + StandardScaler() (leak-free)  |
+-------------------+---------------------------------------+-----------------------+
                    |                                       |
                    v                                       v
+---------------------------------------+   +---------------------------------------+
|       ACOUSTIC CONTENT EMBEDDING      |   |   COLLABORATIVE FILTERING EMBEDDING   |
|                                       |   |                                       |
| - 12 Scaled Audio Features            |   | - Sparse Matrix (Playlists x Tracks)  |
| - PCA (n_components=8, 91.5% variance)|   | - Truncated SVD (32 latent dims)      |
| - L2-Normalized Vector (e_audio)      |   | - L2-Normalized Vector (e_CF)         |
+-------------------+-------------------+   +-------------------+-------------------+
                    |                                           |
                    +---------------------+---------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                            HYBRID LATE-FUSION EMBEDDING                           |
|       e_hybrid = [ sqrt(1-alpha)*e_audio , sqrt(alpha)*e_CF ]   (alpha = 0.6)     |
|   - Graceful fallback: tracks without playlist co-occurrences use audio (alpha=0) |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        SERIALIZED BUNDLE (song_models.joblib)                     |
|   - Catalog metadata (track_id, track_name, artists, genres, explicit)            |
|   - 40-dimensional hybrid embeddings & fast index lookup                          |
|   - Fitted PCA projection pipeline                                                |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                                PRODUCTION SERVING                                 |
|   - Multi-threaded Python HTTP Server (ThreadingHTTPServer, zero external deps)   |
|   - REST Endpoints: GET /health, GET /search?q=..., GET /recommend?track_id=...   |
|   - Interactive Browser API Console (web/index.html, console.js, console.css)     |
+-----------------------------------------------------------------------------------+
```

---

## 3. Data Sources & Feature Engineering

### 3.1 Datasets
1. **`dataset.csv` (Spotify 114k Tracks):**
   - 114,000 raw records collected via the Spotify Web API.
   - 89,740 unique tracks across 114 genre tags after deduplication.
   - Core audio attributes: `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `mode`.
2. **`mpd.slice.0-999.json` (Spotify Million Playlist Dataset - MPD):**
   - 1,000 real user-curated Spotify playlists released for the RecSys Challenge.
   - 67,503 track occurrences representing human contextual association (party, workout, study, chill, nostalgia).

### 3.2 Preprocessing & Feature Engineering
- **Genre Aggregation:** In the raw dataset, the same song appears multiple times under different genre labels. The pipeline groups all genres for a single `track_id` into a union set (e.g., `"pop|dance|electropop"`), then deduplicates to 1 unique row per track ID.
- **`duration_min`:** Milliseconds converted to minutes (`duration_ms / 60000`) for balanced scaling.
- **`rhythmic_drive`:** Interactive feature `danceability * energy` quantifying rhythmic propulsion.
- **Leakage Prevention:** `SimpleImputer(strategy="median")` and `StandardScaler()` are strictly wrapped in an `sklearn.pipeline.Pipeline`, fitted only inside training partitions.

---

## 4. Unsupervised Hybrid Recommender Architecture

### 4.1 Content-Based Acoustic Component (PCA)
- Acoustic features have significant collinearity (e.g., `energy` vs. `loudness` has Pearson $r = 0.76$).
- Applying **Principal Component Analysis (`PCA(n_components=0.90)`)** compresses the 12 scaled audio predictors into **8 orthogonal principal components**, explaining **91.46%** of the total variance while eliminating redundant dimensions and accelerating distance calculations.

### 4.2 Collaborative Filtering Component (Truncated SVD)
- User playlist habits contain cultural and artist affinity that audio features alone cannot capture.
- A sparse interaction matrix $R \in \mathbb{R}^{P \times M}$ is constructed (where $P = 1,000$ playlists, $M = 34,443$ unique tracks):
  $$R_{p, t} = 1 \quad \text{if track } t \text{ is in playlist } p$$
- We compute **Truncated Singular Value Decomposition (SVD)**:
  $$R \approx U \Sigma V^T$$
  The item embedding matrix is $V \Sigma$, producing a **32-dimensional latent representation** for each track based on user playlist co-occurrences.

### 4.3 Hybrid Late Fusion Embedding
Both embedding spaces are $L_2$-normalized:
$$\hat{\mathbf{e}}_{\text{audio}} = \frac{\mathbf{e}_{\text{audio}}}{\|\mathbf{e}_{\text{audio}}\|_2}, \quad \hat{\mathbf{e}}_{\text{CF}} = \frac{\mathbf{e}_{\text{CF}}}{\|\mathbf{e}_{\text{CF}}\|_2}$$
They are concatenated using a weighting parameter $\alpha = 0.6$:
$$\mathbf{e}_{\text{hybrid}} = \left[ \sqrt{1 - \alpha} \cdot \hat{\mathbf{e}}_{\text{audio}}, \; \sqrt{\alpha} \cdot \hat{\mathbf{e}}_{\text{CF}} \right]$$
- **Cold-Start Handling:** For catalog tracks that have no playlist co-occurrences in the MPD slice, $\hat{\mathbf{e}}_{\text{CF}} = \mathbf{0}$. The embedding naturally falls back to acoustic content similarity ($\alpha = 0$).

### 4.4 Nearest-Neighbor Retrieval
To recommend tracks for seed song $s$:
1. Calculate Euclidean distance (or cosine distance over unit vectors) between $\mathbf{e}_{\text{hybrid}}(s)$ and all catalog embeddings.
2. Filter candidates based on user flags (e.g., `clean_only=True` excludes explicit songs).
3. Sort top-$k$ nearest candidates deterministically using `(distance, track_id)`.

---

## 5. Model Benchmarking Across AIML Syllabus Models

We tested different unsupervised models from the **AIML Theory Syllabus** (Units 4 and 6) on real human-curated playlists from the **Spotify Million Playlist Dataset (MPD)** across 717 untouched playlists:

| Model | Syllabus Reference | MRR | Hit@10 (%) | Hit@20 (%) | Hit@50 (%) | Recall@50 (%) | Cold-Start Capable? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Uniform Random Baseline* | Baseline | 0.00016 | 0.00% | 0.14% | 0.42% | 0.016% | Yes |
| **1. Raw Audio $k$-NN** | Unit 4: $k$-Nearest Neighbors | 0.0041 | 1.53% | 2.23% | 3.91% | 0.55% | Yes |
| **2. $k$-Means Clustering ($K=25$)** | Unit 6: Partitional Clustering | 0.0026 | 0.56% | 1.12% | 1.67% | 0.28% | Yes |
| **3. PCA Dimensionality Reduction** | Unit 6: Dimensionality Reduction | 0.0025 | 0.28% | 1.12% | 2.51% | 0.25% | Yes |
| **4. Pure Latent SVD Factorization** | Unit 6: Matrix Factorization | 0.3449 | 49.79% | 58.86% | 72.80% | 41.36% | **No** (Fails on uncurated tracks) |
| **5. Hybrid Ensemble (PCA + SVD)** 🏆 | **Unit 6: Joint Latent Space** | **0.2469** | **41.56%** | **49.09%** | **57.04%** | **22.46%** | **Yes** (Graceful acoustic fallback) |

---

## 6. Evaluation Metrics: Definitions & Academic Justification

### 6.1 Metric Definitions & Intuition

Because recommendation is an **information retrieval and item ranking task** across an 89,740-track catalog, standard supervised metrics (such as MSE or standard 0/1 accuracy) are mathematically inapplicable. The benchmark employs industry-standard ranking metrics:

1. **Hit Rate @ $K$ (`Hit@K`):**
   - *Intuition:* Did the recommender surface at least one track that the user actually placed in that playlist within its top $K$ suggestions?
   - *Formula:*
     $$\text{Hit@}K = \frac{1}{|P|} \sum_{p \in P} \mathbb{I}\left( |\text{Top-}K(p) \cap \text{GroundTruth}(p)| > 0 \right)$$
   - *Meaning of our result:* **41.56% Hit@10** means that in over 4 out of every 10 real playlists, the user found a song they wanted within the first 10 suggestions.

2. **Mean Reciprocal Rank (`MRR`):**
   - *Intuition:* How high up in the recommendation list does the first relevant song appear?
   - *Formula:*
     $$\text{MRR} = \frac{1}{|P|} \sum_{p \in P} \frac{1}{\text{rank}_1(p)}$$
   - *Meaning of our result:* An MRR of **0.2469** indicates that on average, the first relevant song appears at rank **~4** ($\frac{1}{4} = 0.25$), compared to rank >400 for raw audio models.

3. **Recall @ $K$ (`Recall@K`):**
   - *Intuition:* What proportion of the user's entire playlist was recovered in the top $K$ picks?
   - *Formula:*
     $$\text{Recall@}K = \frac{|\text{Top-}K \cap \text{GroundTruth}|}{|\text{GroundTruth}|}$$
   - *Meaning of our result:* **Recall@50 of 22.46%** means top 50 picks recover nearly a quarter of all songs in the user's playlist from a single seed track.

4. **Genre Precision @ 10 (`genre_precision_at_10`):**
   - *Intuition:* Are the recommended songs stylistically coherent with the seed track?
   - *Result:* **13.96%** (compared to **1.52%** for random chance, a ~9× boost).

### 6.2 Alignment with Practical Exam Rubric (Section G)

Section G states: *"Use evaluation metric to measure the performance of the model and show it (e.g. confusion metric, MSE, MAE, ROC etc…). Evaluate the strengths and limitations of various AI and ML approaches, employing appropriate evaluation metrics."*

- **"Employing appropriate evaluation metrics":** The rubric lists MSE/MAE/ROC as illustrative examples (`e.g.`). In recommender systems, MSE/MAE are mathematically undefined because there is no numeric regression target. Using ranking metrics (Hit@K, MRR, Recall@K) strictly follows state-of-the-art information retrieval methodology.
- **"Test on unseen data":** Evaluated on **717 untouched human-curated playlists** from Spotify MPD.
- **"Evaluate strengths and limitations":** Analyzed the **Cold-Start trade-off** between pure SVD (high score on known tracks, fails on new tracks) vs. pure PCA (universal coverage, poor curation accuracy) vs. the Hybrid Ensemble (best of both worlds).
- **"Comparative analysis with other ML models":** Directly compared **5 distinct models from Units 4 and 6**.

---

## 7. Decision-Guiding Visualizations

Every chart generated in `run/` explicitly justifies an architectural decision:

1. **`decisions_and_inferences.png` (Recommender Decision Matrix):**
   - **Panel 1 (Syllabus Models Comparison):** Visually compares MRR, Hit@10, and Hit@50 across Raw Audio $k$-NN, $k$-Means, PCA, and the Hybrid Ensemble. Justifies deploying the Hybrid model.
   - **Panel 2 (Alpha Sensitivity Curve):** Visualizes the trade-off between audio discovery and collaborative curation across $\alpha \in [0.2, 0.9]$. Justifies setting $\alpha = 0.6$ for balanced performance.
2. **`exploration.png` (Audio Feature Analysis):**
   - **Panel 1 (Distributions):** Shows variance differences across core audio attributes.
   - **Panel 2 (PCA Scree Plot):** Shows 8 components capture 91.5% variance, justifying the 8-dimensional audio reduction cutoff.
   - **Panel 3 (Energy vs. Loudness Scatter):** Confirms acoustic collinearity ($r = 0.76$).
   - **Panel 4 (Correlation Heatmap):** Pairwise correlation matrix across audio features.

---

## 8. Production Architecture & Serving

The system includes a zero-dependency HTTP server built directly into `song_ml.py`:
- **Server:** `ThreadingHTTPServer` bound to `127.0.0.1:8000`.
- **Model Bundle:** `run/song_models.joblib` loaded once into memory at startup.

### API Endpoints
- `GET /health` &rarr; Checks cluster status and reports total tracks indexed:
  ```json
  {"status": "ok", "tracks": 89740}
  ```
- `GET /search?q=<term>` &rarr; Case-insensitive substring search over song titles and artists (returns up to 20 tracks).
- `GET /recommend?track_id=<id>&k=<int>&clean_only=<bool>` &rarr; Returns top-$k$ nearest hybrid neighbors with distances:
  ```json
  [
    {
      "track_id": "3NpbGCDrcQTERaZb5dHhd3",
      "track_name": "Nain Ta Heere (From \"Jugjugg Jeeyo\")",
      "artists": "Guru Randhawa;Asees Kaur",
      "track_genre": "hip-hop|pop",
      "explicit": false,
      "audio_distance": 0.1743
    }
  ]
  ```
- `GET /` &rarr; Serves the interactive browser API console (`web/index.html`, `console.js`, `console.css`).

---

## 9. Codebase File Structure

| File / Folder | Role & Description |
| :--- | :--- |
| `song_ml.py` | Core pipeline: Data loading, EDA, PCA feature space, SVD CF, bundle serialization, CLI, and HTTP server. |
| `evaluate_mpd.py` | Standalone validation script running Leave-One-Out playlist continuation on Spotify MPD (MRR, Hit@K, Recall@K). |
| `convert_report.py` | Automated build script that transforms Markdown reports into styled HTML and PDF. |
| `PRACTICAL_EXAMINATION_REPORT.md` | Complete academic report covering Sections A through I of the Practical Exam. |
| `PRACTICAL_EXAMINATION_REPORT.pdf` | Formatted printable PDF report with embedded charts. |
| `dataset.csv` | 114,000-track primary dataset with audio attributes and genre tags. |
| `mpd.slice.0-999.json` | 1,000 real Spotify playlists used for collaborative filtering. |
| `run/` | Directory containing `song_models.joblib`, visualization PNGs, and evaluation results. |
| `web/` | Frontend browser console (`index.html`, `console.css`, `console.js`). |

---

## 10. How to Run & Reproduce

```bash
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Train the hybrid recommender bundle
python song_ml.py train dataset.csv --playlists mpd.slice.0-999.json

# 3. Evaluate recommender quality on Spotify playlists
python evaluate_mpd.py

# 4. Get CLI recommendations for a track
python song_ml.py recommend 5SuOikwiRyPMVoIQDJUgSV --k 5

# 5. Launch the live HTTP API server and browser console
python song_ml.py serve --port 8000
# Open http://127.0.0.1:8000 in your browser
```
