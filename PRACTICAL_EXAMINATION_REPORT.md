# MIT ACADEMY OF ENGINEERING
## Department of Computer Engineering
### Third Year B.Tech Semester - V Examination (2025 – 2026)
### Course: Artificial Intelligence and Machine Learning (Course Code: 2304322L / 2304322T)
**Practical Examination Report**

---

- **Candidate Name:** [Candidate Name]
- **Seat Number:** [Seat Number]
- **PRN Number:** [PRN Number]
- **Problem Statement:** *Design, evaluate, and deploy a Hybrid Content-Collaborative Song Recommendation and Popularity Prediction Engine using syllabus-aligned Machine Learning algorithms and Ensemble techniques.*

---

## Executive Summary
This project addresses the real-world challenge of music discovery and song popularity forecasting. By integrating **acoustic content analysis** (114,000 Spotify tracks) with **real user co-occurrence patterns** (Spotify Million Playlist Dataset), we build a **Hybrid Recommender Engine** alongside supervised classification and regression models aligned with the AIML syllabus (Units 3, 4, 5, and 6). Every exploratory visualization is tied directly to architectural and modeling choices, and the final evaluated bundle is served via a live REST API and web console.

```mermaid
flowchart LR
    A["Raw Data (dataset.csv + MPD)"] --> B["Data Cleaning & Imputation"]
    B --> C["Feature Engineering & Scaling"]
    C --> D1["Unsupervised PCA (8 Dim) + CF SVD (32 Dim)"]
    C --> D2["Supervised Models & Ensembles (Bagging/Boosting/Voting)"]
    D1 --> E["Hybrid Song Recommender (Nearest Neighbors)"]
    D2 --> F["Popularity Class & Score Predictor"]
    E --> G["Production REST API & Browser Console"]
    F --> G
```

---

## Section A: Data Collection & Attribute Properties [2 Marks | CO1, L3]

### Datasets Used
1. **Primary Track & Audio Features Dataset (`dataset.csv`)**
   - **Source:** [Spotify 114k Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/spotify-tracks-dataset) / [Hugging Face Mirror](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)
   - **Scale:** 114,000 raw rows; 89,740 unique tracks across 114 genres.
2. **User Preferences Dataset (`mpd.slice.0-999.json`)**
   - **Source:** [Spotify Million Playlist Dataset (MPD) Challenge](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge) / [Hugging Face Mirror](https://huggingface.co/datasets/jaxliu/Spotify_Million_Playlist_Dataset_Challenge)
   - **Scale:** 1,000 real Spotify playlists; 67,503 track occurrences representing explicit human curation.

### Attribute Properties & Data Dictionary
| Attribute | Data Type | Range / Unit | Description & Modeling Role |
| :--- | :--- | :--- | :--- |
| `track_id` | String / Nominal | 22-char alphanumeric | Unique Spotify track identifier; primary indexing key. |
| `track_name` / `artists` | String / Text | — | Track metadata used for search indexing and user queries. |
| `track_genre` | Categorical / String | 114 distinct tags | Aggregated using pipe-delimited strings (`pop\|rock`) per track. |
| `popularity` | Integer / Ratio | $0 - 100$ | Continuous target variable for regression; thresholded at $\ge 60$ for classification. |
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

Descriptive statistics were computed across all numeric attributes using Python (exported in [descriptive_statistics.csv](file:///home/default/Dev/song-rec/run/descriptive_statistics.csv)):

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
| **popularity** | 33.199 | 33.000 | 423.563 | +0.071 | 20.581 |

### Key Statistical Inferences
1. **Severe Positive Skewness in Wordiness & Duration:** `speechiness` ($\text{skew} = +4.55$) and `duration_min` ($\text{skew} = +11.07$) are heavily right-skewed with long outlier tails. **Decision:** Use **Median Imputation** (`SimpleImputer(strategy='median')`) rather than mean imputation to prevent outlier corruption.
2. **High Variance Disparity:** Feature variances range from $0.013$ (`speechiness`) to $907.07$ (`tempo`). **Decision:** Apply **Standardization** (`StandardScaler()`) inside pipelines to equalize feature weighting prior to PCA and distance computations.
3. **Symmetric Target Distribution:** `popularity` exhibits near-zero skewness ($+0.071$) with a mean of $33.20$ and median of $33.00$, confirming standard normal-like dispersion for continuous regression.

---

## Section C: Data Visualizations & Decision-Guiding Inferences [2 Marks | CO1, L3]

Visualizations were explicitly designed to justify modeling choices.

![Decisions and Inferences](run/decisions_and_inferences.png)

```carousel
![Decisions Matrix](run/decisions_and_inferences.png)
<!-- slide -->
![Exploration EDA](run/exploration.png)
<!-- slide -->
![Model ROC and Confusion Matrix](run/classification.png)
```

### Visual Observations & Decisions Derived

| Visualization | Observed Pattern | Architectural & Modeling Decision |
| :--- | :--- | :--- |
| **1. Target Class Imbalance** *(Panel 1)* | **89.1%** of tracks have popularity $<60$, while only **10.9%** achieve $\ge 60$. | **Reject raw accuracy** as evaluation metric. Use **Stratified K-Fold** splitting and apply **`class_weight="balanced"`** to penalize minority false negatives. |
| **2. PCA Scree Plot** *(Panel 2)* | Multicollinearity between predictors (e.g. `energy` vs. `loudness` $r = 0.76$). 8 components capture **91.47%** of total variance. | Reduce 12 predictors down to **8 orthogonal principal components** for the Euclidean Nearest-Neighbor space to eliminate redundant dimensions and speed up retrieval. |
| **3. Correlation with Popularity** *(Panel 3)* | Linear correlations with popularity are negligible ($|r| \le 0.13$). Loudness ($r=0.07$) and danceability ($r=0.06$) are weak linear predictors. | **Reject pure linear content models.** Integrate **Collaborative Filtering SVD embeddings** from user playlists and adopt **non-linear tree-based ensembles**. |
| **4. Single Estimators vs. Ensembles** *(Panel 4)* | Random Forest Bagging and Voting Ensembles outperform single Decision Trees and Logistic Regression across F1 and ROC-AUC. | Deploy **Random Forest Bagging** as the primary classifier and **Voting Regressors** in production. |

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
   - *Operation:* `StandardScaler()` normalizes each feature to zero mean and unit variance ($\mu=0, \sigma=1$).

---

## Section E: Data Splitting & Cross-Validation [2 Marks | CO2, L3]

### Splitting Scheme
- **Test Set Partition:** 80% Train (71,792 tracks) / 20% Holdout Test (17,948 tracks), fixed with `random_state=42`.
- **Stratification:** Splitting is stratified by the binary target ($y \ge 60$) to guarantee identical 89.1% / 10.9% positive class distributions across both partitions.

### Cross-Validation Strategy
- **Classification CV:** 3-fold **Stratified K-Fold** (`StratifiedKFold(n_splits=3, shuffle=True)`), scoring for **F1-Score**.
- **Regression CV:** 3-fold **K-Fold** (`KFold(n_splits=3, shuffle=True)`), scoring for **Negative Root Mean Squared Error** (`neg_root_mean_squared_error`).
- **Data Leakage Prevention:** Every transformation (imputation, scaling, polynomial expansion) is encapsulated within an `sklearn.pipeline.Pipeline`, ensuring no test fold information leaks into training.

---

## Section F & G: Algorithm Implementation, Hyperparameter Tuning & Evaluation [12 Marks | CO2-3, L4-5]

All models were implemented strictly from the **AIML Theory Syllabus** (Units 3, 4, 5, and 6) and tuned via `GridSearchCV`.

### 1. Classification Models (Predicting Popularity $\ge 60$)

| Model Family | Syllabus Reference | Optimal Hyperparameters | CV F1 Score | Test F1 | Test ROC-AUC | Test Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Unit 4 | $C=0.1$, `class_weight='balanced'` | 0.2488 | 0.2428 | 0.6391 | 53.54% |
| **Decision Tree** | Unit 5 | `max_depth=4`, `criterion='gini'` | 0.2593 | 0.2544 | 0.6470 | 57.90% |
| **AdaBoost (Boosting)** | Unit 5 Self-Study | `n_estimators=100`, $\text{lr}=1.0$ | 0.0023 | 0.0081 | 0.6812 | 89.09% |
| **Ensemble Voting** | Unit 5 | Soft Voting (LR + DT + RF) | 0.2701 | 0.2664 | 0.6867 | 55.29% |
| **Random Forest (Bagging)** 🏆 | **Unit 5** | `n_estimators=50`, `max_depth=10` | **0.2835** | **0.2815** | **0.7024** | **60.95%** |

*Baseline:* Majority-class classifier achieves 89.07% accuracy but $0.0$ F1 and $0.50$ AUC.
*Winner:* **Random Forest (Bagging)** outperforms baseline models by +16% in F1 score and achieves the highest ROC-AUC (**0.7024**).

---

### 2. Regression Models (Predicting Continuous Popularity 0–100)

| Model Family | Syllabus Reference | Optimal Hyperparameters | CV RMSE | Test RMSE | Test MAE | Test $R^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| *Mean Baseline* | Reference | Always predicts $\bar{y}_{\text{train}} = 33.20$ | 20.67 | 20.67 | 17.12 | 0.000 |
| **Multiple Linear Regression** | Unit 3 | Ordinary Least Squares | 20.23 | 20.37 | 16.84 | 0.029 |
| **Ridge Regression** | Unit 3 Self-Study | $\alpha = 10.0$ | 20.23 | 20.37 | 16.84 | 0.029 |
| **Polynomial Regression** | Unit 3 | Degree $d=2$ | 19.73 | 19.92 | 16.15 | 0.072 |
| **Ensemble Voting Regressor** | Unit 5 | Average (LR + Ridge + RF) | 19.71 | 19.83 | 16.32 | 0.080 |
| **Random Forest Regressor** 🏆 | **Unit 5** | `n_estimators=50`, `max_depth=12` | **18.93** | **18.96** | **15.19** | **0.159** |

*Winner:* **Random Forest Regressor (Bagging)** achieved the lowest error ($\text{RMSE} = 18.96$) and explained over 5× more variance ($R^2 = 0.159$) than standard linear regression ($R^2 = 0.029$).

---

### 3. Recommender Evaluation on Spotify Million Playlist Dataset (MPD)
We benchmarked the recommender system on 717 real human-curated playlists from the MPD:

| Metric | Random Baseline | Audio Content Only (PCA) | **Hybrid Recommender (Audio + CF SVD)** | Relative Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Reciprocal Rank (MRR)** | 0.00016 | 0.00264 | **0.2460** | **~93× higher** |
| **Hit@5** | 0.00% | 0.28% | **32.78%** | **~117× higher** |
| **Hit@10** | 0.00% | 0.42% | **41.42%** | **~98× higher** |
| **Hit@20** | 0.14% | 0.84% | **49.09%** | **~58× higher** |
| **Hit@50** | 0.42% | 2.09% | **56.90%** | **~27× higher** |
| **Recall@50** | 0.016% | 0.242% | **22.40%** | **~93× higher** |

---

## Section H: Production Deployment & Scalability [6 Marks | CO4, L5]

### Architecture & Service Design
- **Built-in Web Server:** [song_ml.py](file:///home/default/Dev/song-rec/song_ml.py) embeds a multi-threaded HTTP server (`ThreadingHTTPServer`) with zero external web framework dependencies.
- **Model Bundle Serialization:** All PCA transformers, collaborative embeddings, lookup hash maps, and winning ensemble models are bundled into `run/song_models.joblib` with gzip level-3 compression.
- **REST API Endpoints:**
  - `GET /health`: Cluster health check returning total catalog tracks indexed.
  - `GET /search?q=<query>`: Substring search across titles and artists returning up to 20 results.
  - `GET /recommend?track_id=<id>&k=<int>&clean_only=<bool>`: Sub-10ms nearest-neighbor retrieval with dual model popularity scores.
- **Browser API Console:** Interactive frontend ([web/index.html](file:///home/default/Dev/song-rec/web/index.html)) enabling real-time queries and visual inspections.

### Production Scalability & Ethical Considerations
1. **Low-Latency Retrieval:** Candidate distances use vector operations; for larger catalogs ($>10^7$ songs), approximate nearest neighbors (HNSW / FAISS) can be dropped in without changing the API contract.
2. **Cold-Start Handling:** Songs lacking user playlist history gracefully fall back to $L_2$-normalized audio embeddings ($\alpha=0.0$).
3. **Ethical Moderation:** Integrated `clean_only=true` filter allows content-sensitive environments to exclude explicit tracks.

---

## Section I: Oral Presentation & Viva Q&A Guide [4 Marks | CO4, L5]

### Sample Viva Questions & Defenses
- **Q1: Why did you choose Random Forest over single Decision Trees?**
  - *Answer:* Single trees suffer from high variance and easily overfit noisy acoustic attributes. Random Forest averages decorrelated bootstrap trees (Bagging), reducing variance and improving test ROC-AUC from 0.647 to 0.702.
- **Q2: Why is raw accuracy deceptive for your classification model?**
  - *Answer:* Only 10.9% of songs have popularity $\ge 60$. A naive baseline predicting all 0s achieves 89.07% accuracy while failing completely on true positive detection. Hence, we optimized and evaluated on F1-score and ROC-AUC with balanced class weights.
- **Q3: What value does Collaborative Filtering add when you already have audio features?**
  - *Answer:* Acoustic similarity only ensures songs sound alike; it cannot capture cultural affinity, artist fandom, or playlist themes. SVD factorization on the Spotify MPD increased Hit@10 from 0.42% to 41.42% (~98× boost).
- **Q4: How did visualizations guide your preprocessing?**
  - *Answer:* The correlation heatmap revealed that `energy` and `loudness` were collinear ($r=0.76$). The PCA scree plot showed 8 components preserve 91.47% variance, guiding our dimensionality reduction to 8 dimensions.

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
