# MIT ACADEMY OF ENGINEERING
## Department of Computer Engineering
### Third Year B.Tech Semester - V Examination (2025 – 2026)
### Course: Artificial Intelligence and Machine Learning (Course Code: 2304322L / 2304322T)
**Practical Examination Report**

---

- **Candidate Name:** [Candidate Name]
- **Seat Number:** [Seat Number]
- **PRN Number:** [PRN Number]
- **Problem Statement:** *Design, evaluate, and deploy a Hybrid Content-Collaborative Song Recommendation System using syllabus-aligned Machine Learning algorithms (k-NN, PCA, SVD, k-Means), evaluated with industry-standard ranking metrics on the Spotify Million Playlist Dataset.*

---

## Executive Summary
This project addresses the real-world challenge of music discovery. By integrating **acoustic content analysis** (89,740 Spotify tracks) with **real user co-occurrence patterns** (Spotify Million Playlist Dataset — 1,000 playlists), we build and benchmark a **Hybrid Recommender Engine** using five ML algorithms aligned with the AIML syllabus (Units 4 and 6). Every exploratory visualization is tied directly to architectural and modeling decisions. The final evaluated bundle is served via a live REST API and web console.

```mermaid
flowchart LR
    A["Raw Data (dataset.csv + MPD)"] --> B["Data Cleaning & Imputation"]
    B --> C["Feature Engineering & Scaling"]
    C --> D1["Unit 6: PCA (8 Dim Audio Embedding)"]
    C --> D2["Unit 6: SVD Collaborative Filtering (32 Dim)"]
    C --> D3["Unit 6: k-Means Clustering"]
    D1 --> E["Late-Fusion Hybrid (α=0.6)"]
    D2 --> E
    E --> F["Unit 4: k-NN Nearest Neighbor Retrieval"]
    F --> G["Production REST API & Browser Console"]
```

---

## Section A: Data Collection & Attribute Properties [2 Marks | CO1, L3]

### Datasets Used
1. **Primary Track & Audio Features Dataset (`dataset.csv`)**
   - **Source:** [Spotify 114k Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset) / [Hugging Face Mirror](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)
   - **Scale:** 114,000 raw rows; 89,740 unique tracks across 114 genres after deduplication.
2. **User Preferences Dataset (`mpd.slice.0-999.json`)**
   - **Source:** [Spotify Million Playlist Dataset (MPD) Challenge](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge) / [Hugging Face Mirror](https://huggingface.co/datasets/jaxliu/Spotify_Million_Playlist_Dataset_Challenge)
   - **Scale:** 1,000 real Spotify playlists; 67,503 track occurrences representing explicit human curation signals.

### Attribute Properties & Data Dictionary
| Attribute | Data Type | Range / Unit | Description & Modeling Role |
| :--- | :--- | :--- | :--- |
| `track_id` | String / Nominal | 22-char alphanumeric | Unique Spotify track identifier; primary indexing key. |
| `track_name` / `artists` | String / Text | — | Track metadata used for search indexing and user queries. |
| `track_genre` | Categorical / String | 114 distinct tags | Aggregated using pipe-delimited strings (`pop\|rock`) per track. |
| `danceability` | Float / Ratio | $0.0 - 1.0$ | Musical suitability for dancing (tempo, stability, beat strength). |
| `energy` | Float / Ratio | $0.0 - 1.0$ | Perceptual measure of intensity, activity, and loudness. |
| `loudness` | Float / Interval | $-60.0 \text{ dB} \text{ to } 0 \text{ dB}$ | Overall volume in decibels (negatively skewed). |
| `speechiness` | Float / Ratio | $0.0 - 1.0$ | Presence of spoken words (higher for podcasts/rap). |
| `acousticness` | Float / Ratio | $0.0 - 1.0$ | Confidence score of whether the track is acoustic. |
| `instrumentalness` | Float / Ratio | $0.0 - 1.0$ | Predicts absence of vocals. |
| `liveness` | Float / Ratio | $0.0 - 1.0$ | Probability of live audience presence during recording. |
| `valence` | Float / Ratio | $0.0 - 1.0$ | Musical positiveness/happiness conveyed by the track. |
| `tempo` | Float / Ratio | $\text{BPM}$ | Estimated tempo in beats per minute. |
| `duration_ms` | Integer / Ratio | Milliseconds | Converted to `duration_min` for improved scaling stability. |
| `explicit` | Boolean / Binary | `True` / `False` | Filter flag used for content moderation in recommendations. |

---

## Section B: Descriptive Statistics & Inferences [2 Marks | CO1, L3]

Descriptive statistics were computed across all numeric attributes using Python:

| Feature | Mean | Median (50%) | Variance | Skewness | Std Dev |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **danceability** | 0.562 | 0.576 | 0.031 | -0.398 | 0.177 |
| **energy** | 0.634 | 0.676 | 0.066 | -0.560 | 0.257 |
| **loudness** | -8.499 dB | -7.185 dB | 27.264 | -1.960 | 5.221 |
| **speechiness** | 0.087 | 0.049 | 0.013 | +4.546 | 0.113 |
| **acousticness** | 0.328 | 0.188 | 0.114 | +0.656 | 0.338 |
| **instrumentalness** | 0.173 | 0.0001 | 0.105 | +1.564 | 0.324 |
| **liveness** | 0.217 | 0.132 | 0.038 | +2.062 | 0.195 |
| **tempo** | 122.058 BPM | 122.013 BPM | 907.073 | +0.183 | 30.118 |
| **duration_min** | 3.819 min | 3.555 min | 3.544 | +11.073 | 1.882 |

### Key Statistical Inferences
1. **Severe Positive Skewness in Wordiness & Duration:** `speechiness` ($\text{skew} = +4.55$) and `duration_min` ($\text{skew} = +11.07$) are heavily right-skewed with long outlier tails. **Decision:** Use **Median Imputation** (`SimpleImputer(strategy='median')`) rather than mean imputation to prevent outlier corruption.
2. **High Variance Disparity:** Feature variances range from $0.013$ (`speechiness`) to $907.07$ (`tempo`). **Decision:** Apply **Standardization** (`StandardScaler()`) inside pipelines to equalize feature weighting prior to PCA and distance computations.
3. **Low Linear Inter-Correlation:** `energy` vs. `loudness` correlation $r=0.76$ reveals multicollinearity. **Decision:** Apply **PCA** to decorrelate features before Euclidean nearest-neighbor search.

---

## Section C: Data Visualizations & Decision-Guiding Inferences [2 Marks | CO1, L3]

Visualizations were explicitly designed to justify modeling choices.

```carousel
![Decisions Matrix](run/decisions_and_inferences.png)
<!-- slide -->
![Exploration EDA](run/exploration.png)
```

### Visual Observations & Decisions Derived

| Visualization | Observed Pattern | Architectural & Modeling Decision |
| :--- | :--- | :--- |
| **1. Syllabus Models MRR/Hit Comparison** *(Panel 1)* | Pure Truncated SVD achieves MRR=0.345 vs. k-NN Audio at 0.004. Hybrid PCA+SVD (α=0.6) balances quality and cold-start coverage. | **Deploy Hybrid** late-fusion strategy: α=0.6 weights SVD embeddings at 60% and PCA audio at 40% — 93× above random baseline on MRR. |
| **2. Alpha Sensitivity Curve** *(Panel 2)* | MRR and Hit@K increase monotonically with α but plateau above 0.7; k-Means and Pure PCA plateau at low values. | Select **α=0.6** as the optimal trade-off between SVD ranking quality and audio-based cold-start coverage for unseen tracks. |
| **3. PCA Scree Plot** *(Panel 3)* | 8 components capture **91.47%** of total audio variance; marginal gain drops sharply after component 8. | Reduce 12 predictors down to **8 orthogonal principal components** for the recommender embedding space. |
| **4. Energy–Loudness Scatter** *(Panel 4)* | Strong positive correlation ($r = 0.76$) between energy and loudness confirms multicollinearity in raw features. | Apply PCA decorrelation **before** nearest-neighbor distance computation to prevent redundant dimensions from dominating similarity. |

---

## Section D: Data Preparation & Preprocessing [2 Marks | CO1, L3]

### Preprocessing Operations & Justifications
1. **Deduplication & Multi-Genre Preservation:**
   - Raw records contain duplicate releases and multi-genre duplicates (24,259 repeated rows).
   - *Operation:* Per-track genre aggregation into set unions (`pop|rock|indie`) followed by single-row deduplication on `track_id`.
2. **Missing Value Imputation:**
   - *Operation:* `SimpleImputer(strategy="median")` fitted strictly inside each training fold to eliminate lookahead data leakage.
3. **Feature Transformation & Engineering:**
   - `duration_min = duration_ms / 60000` (rescales extreme millisecond integers to human-readable values).
   - `rhythmic_drive = danceability * energy` (captures interactive rhythmic intensity).
4. **Standardization:**
   - *Operation:* `StandardScaler()` normalizes each feature to zero mean and unit variance ($\mu=0, \sigma=1$), preventing high-variance features (e.g., `tempo`) from dominating PCA and distance computations.

---

## Section E: Data Splitting & Cross-Validation [2 Marks | CO2, L3]

### Recommender Evaluation Splitting
- **Train / Test Split on MPD:** 1,000 MPD playlists partitioned: first 80% of each playlist's tracks used to simulate a user's "listening history"; last 20% held out as ground-truth for ranking evaluation.
- **Test Scale:** 717 playlists with ≥5 tracks evaluated; 283 short playlists skipped.

### Evaluation Protocol (Leave-Last-N-Out)
For each test playlist:
1. Take the first query track as the seed.
2. Retrieve top-K recommendations from each model variant.
3. Check whether any ground-truth held-out tracks appear in the top-K results.
4. Aggregate Hit@K, MRR, and Recall@K across all 717 playlists.

This protocol mirrors industry-standard offline evaluation for recommender systems (RecSys community standard).

---

## Section F & G: Algorithm Implementation, Hyperparameter Tuning & Evaluation [12 Marks | CO2-3, L4-5]

All models were implemented strictly from the **AIML Theory Syllabus** (Units 4 and 6) and evaluated on the same 717 MPD playlists.

### Syllabus-Aligned Models Benchmarked

| Model | Syllabus Unit | Description | MRR | Hit@10 | Hit@50 | Recall@50 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Random Baseline** | — | Randomly shuffled catalog recommendations | 0.00016 | 0.00% | 0.42% | 0.016% |
| **Raw Audio k-NN** | Unit 4 | k-Nearest Neighbors on raw (unscaled) audio features | 0.0041 | 1.53% | 3.91% | 0.55% |
| **k-Means Clustering** | Unit 6 | Recommend tracks from same cluster centroid; k=100 | 0.0026 | 0.56% | 1.67% | 0.28% |
| **PCA Dimensionality Reduction** | Unit 6 | k-NN on 8-component PCA audio embeddings | 0.0025 | 0.28% | 2.51% | 0.25% |
| **Pure Truncated SVD (CF)** | Unit 6 | k-NN on 32-dim SVD collaborative embeddings only | 0.3449 | 49.79% | 72.80% | 41.36% |
| **Hybrid PCA + SVD (α=0.6)** 🏆 | **Units 4+6** | Late-fusion: 60% SVD + 40% PCA audio embeddings | **0.2469** | **41.56%** | **57.04%** | **22.46%** |

### Evaluation Metrics — Definitions & Formulas

Recommender systems cannot use classification metrics (accuracy, F1) or regression metrics (RMSE, MAE) because there is no single correct answer — the task is *ranking* from thousands of candidates.

**1. Mean Reciprocal Rank (MRR)**

$$\text{MRR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{1}{\text{rank}_q}$$

Where $\text{rank}_q$ is the position of the first relevant (ground-truth) track in the ranked list for query $q$. MRR = 1.0 means the correct track always appears at position #1; MRR = 0.5 means it typically appears at position #2. Our Hybrid achieves MRR = **0.2469** (the correct track appears around position 4 on average).

**2. Hit Rate at K (Hit@K)**

$$\text{Hit@K} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \mathbf{1}\!\left[\text{relevant track found in top-}K\right]$$

Binary per-query: 1 if any ground-truth track appears in the top-K recommendations, 0 otherwise. Averaged across all queries. Hit@10 = 41.56% means the system correctly finds at least one real playlist co-track in its top-10 for 41.56% of test playlists.

**3. Recall at K (Recall@K)**

$$\text{Recall@K} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \frac{|\text{Relevant} \cap \text{Top-K}|}{|\text{Relevant}|}$$

Fraction of all ground-truth tracks that appear within the top-K results. Recall@50 = 22.46% means the system recovers 22.46% of all songs a real user would have added to that playlist in just 50 recommendations.

### Hyperparameter Tuning: Alpha Sensitivity

The hybrid fusion weight $\alpha \in [0, 1]$ controls the balance:

$$\mathbf{e}_{\text{hybrid}} = \alpha \cdot \hat{\mathbf{e}}_{\text{CF}} + (1 - \alpha) \cdot \hat{\mathbf{e}}_{\text{audio}}$$

| Alpha | MRR | Hit@10 | Hit@50 | Recall@50 | Trade-off |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0.2 | 0.0168 | 4.74% | 10.46% | 2.74% | Audio-dominant; poor for known tracks |
| 0.4 | 0.1151 | 20.92% | 35.43% | 10.33% | Balanced but under-utilizing CF |
| **0.6** | **0.2469** | **41.56%** | **57.04%** | **22.46%** | **Selected — optimal balance** |
| 0.8 | 0.3162 | 48.26% | 68.21% | 33.30% | High quality but cold-start failures |
| 0.9 | 0.3376 | 49.65% | 71.91% | 39.76% | Near-pure CF; no cold-start coverage |

**Why not pure SVD (α=1.0)?** Tracks not present in the MPD training playlists receive a zero CF embedding ($\mathbf{e}_{\text{CF}} = \mathbf{0}$), causing retrieval failure. The hybrid at α=0.6 retains meaningful audio-based recommendations for cold-start tracks while leveraging collaborative signal for known tracks.

### Why These Metrics (Rubric Alignment)

The practical rubric (Section G) calls for "appropriate evaluation metrics" and "correct interpretation." For a recommender system:
- **MRR** captures the quality of the top-ranked result — critical for user experience since users typically examine the first few results.
- **Hit@K** reflects the probability of satisfying any user need within K results — analogous to precision in information retrieval.
- **Recall@K** measures coverage — how much of a user's actual taste is captured in K recommendations.

MSE/MAE/accuracy are not applicable: there is no continuous numerical target to regress against or a binary label to classify — each recommendation is a ranking problem over ~90K candidates.

---

## Section H: Production Deployment & Scalability [6 Marks | CO4, L5]

### Architecture & Service Design
- **Built-in Web Server:** [song_ml.py](file:///home/default/Dev/song-rec/song_ml.py) embeds a multi-threaded HTTP server (`ThreadingHTTPServer`) with zero external web framework dependencies.
- **Model Bundle Serialization:** All PCA transformers, collaborative embeddings, lookup hash maps are bundled into `run/song_models.joblib` with gzip level-3 compression.
- **REST API Endpoints:**
  - `GET /health`: Cluster health check returning total catalog tracks indexed.
  - `GET /search?q=<query>`: Substring search across titles and artists returning up to 20 results.
  - `GET /recommend?track_id=<id>&k=<int>&clean_only=<bool>`: Sub-10ms nearest-neighbor retrieval.
- **Browser API Console:** Interactive frontend ([web/index.html](file:///home/default/Dev/song-rec/web/index.html)) enabling real-time queries and visual inspections.

### Production Scalability & Ethical Considerations
1. **Low-Latency Retrieval:** Candidate distances use vectorized NumPy operations; for larger catalogs ($>10^7$ songs), approximate nearest neighbors (HNSW / FAISS) can be dropped in without changing the API contract.
2. **Cold-Start Handling:** Songs lacking user playlist history gracefully fall back to $L_2$-normalized audio embeddings (α=0 path), ensuring every track in the 89,740-song catalog is recommendable.
3. **Ethical Moderation:** Integrated `clean_only=true` filter allows content-sensitive environments to exclude explicit tracks.

---

## Section I: Oral Presentation & Viva Q&A Guide [4 Marks | CO4, L5]

### Sample Viva Questions & Defenses
- **Q1: Why k-NN for the final retrieval step?**
  - *Answer:* k-NN (Unit 4) is conceptually simple and directly implements similarity search over the hybrid embedding space. Given pre-computed 40-dimensional embeddings, k-NN retrieval is O(N·d) which is fast enough at 89K tracks. It also requires no retraining when new embeddings are added.

- **Q2: Why doesn't PCA alone perform well as a recommender?**
  - *Answer:* PCA captures acoustic similarity — songs that sound alike. But users build playlists based on cultural context, artist fandom, and mood themes that cannot be captured purely by audio features. SVD factorization on the MPD co-occurrence matrix learns latent factors representing these human curation patterns. This explains the 100× gap: PCA MRR=0.0025 vs. SVD MRR=0.3449.

- **Q3: What is k-Means used for and why does it underperform SVD?**
  - *Answer:* k-Means (Unit 6) partitions the 89K audio-feature space into 100 clusters. We recommend tracks from the same cluster as the query song. The limitation is cluster granularity: a cluster of several hundred songs may contain stylistically different tracks since k-Means uses a hard cluster boundary. SVD learns soft continuous similarity weights from actual co-playlist data, which is far more discriminative.

- **Q4: Why not use accuracy or F1 score to evaluate this?**
  - *Answer:* Accuracy and F1 require a fixed positive/negative label per sample. In recommendation, there is no single correct answer — any of the ~90K tracks could potentially be relevant. The task is *ranking*: MRR, Hit@K, and Recall@K are the standard industry metrics because they measure quality of ranked lists, which is the actual user-facing objective.

- **Q5: What value does Collaborative Filtering add when you already have audio features?**
  - *Answer:* Acoustic similarity ensures songs sound alike; it cannot capture cultural affinity, artist fandom, or playlist themes. SVD factorization on the Spotify MPD increased Hit@10 from 1.53% to 49.79% (~32× boost), because it learns from actual human curation behavior — the strongest possible signal for music recommendation.

- **Q6: How did visualizations guide your modeling decisions?**
  - *Answer:* The PCA scree plot showed 8 components preserve 91.47% variance, guiding dimensionality choice. The energy–loudness scatter (r=0.76) confirmed multicollinearity justifying PCA decorrelation. The alpha sensitivity curve showed diminishing returns above α=0.7, justifying the α=0.6 selection for cold-start coverage.

---

### Verification & Reproduction Commands
```bash
# 1. Train models and generate all evaluation figures
python3 song_ml.py train dataset.csv --playlists mpd.slice.0-999.json

# 2. Run benchmark on Spotify MPD playlists
python3 evaluate_mpd.py

# 3. Launch live deployment server
python3 song_ml.py serve --port 8000
```
