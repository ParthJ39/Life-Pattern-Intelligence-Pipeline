# Adaptive Multi-Modal Life Pattern Intelligence
*A synthetic-diary generator + emotional-analytics engine*

This project generates a **30-day synthetic diary dataset** and processes it through an **emotion & behavior analytics pipeline**.  
It combines:

- LLM-based diary simulation  
- Sentence-embedding clustering  
- Sentiment analysis  
- Emotional anomaly detection  
- Temporal pattern identification  
- Multi-modal text fusion  
- Visualization of emotional dynamics  
- A final psychologist-style narrative summary  

The system outputs:

- `outputs/final_report.json`: structured insight report  
- Charts in `outputs/charts/`: `timeline.png`, `radar.png`, `motifs.png`  
- Multimodal diary data including text, voice transcript, image caption  

---

## 1. Project Structure

```text
root/
│
├── data-generation/
│   ├── life_pattern_generator.py      # synthetic diary generator
│   ├── demo_chatgpt.json              # example dataset
│   ├── demo_data_2.json               # generated dataset (default output)
│
├── config/
│   └── config.py                      # model + path configuration
│
├── outputs/
│   ├── final_report.json              # generated report (pipeline output)
│   └── charts/
│       ├── timeline.png               # emotional timeline
│       ├── radar.png                  # weekly emotional radar
│       └── motifs.png                 # theme motif bubbles
│
├── health-pipeline.py                 # analytics pipeline
├── stop_words.py                      # custom diary stopwords
└── README.md
```

---

## 2. Features

### A. Diary Simulation (`data-generation/life_pattern_generator.py`)

- Generates **30 days** of diary entries for a fictional professional in Mumbai.
- Each day includes:
  - `text` (diary entry)
  - `voice_transcript` (spoken-style version)
  - optional `image_caption`
  - `location_city` (Mumbai / Bangalore / Pune)
- Enforces a high-level emotional arc:
  - Week 1: normal busy life + weekend fun
  - Week 2: rising work pressure
  - Week 3: disruptions (travel, wedding, exhaustion)
  - Week 4: low mood / burnout → slow recovery → cautiously hopeful ending
- Uses an LLM backend defined in `config/config.py`.
- Validates entries via `pydantic` and injects realistic missing data.


---

### B. Emotional Analytics Pipeline (`health-pipeline.py`)

Given a diary JSON file, the pipeline:

1. **Loads & fuses text**
   - Combines `text`, `voice_transcript`, and optional `image_caption` into `combined_text`.
   - Adds `day_of_week` and ISO `week` features.

2. **Embeddings & theme clustering**
   - Uses `SentenceTransformer('all-MiniLM-L6-v2')` for sentence embeddings.
   - Runs **KMeans** over embeddings for `k` in a range (default 3–6).
   - Picks the best `k` via **silhouette score**.
   - Assigns each entry a `theme_id`.

3. **Keyword-based theme description**
   - Cleans text using a custom set of diary-oriented stopwords (`stop_words.py`).
   - Extracts top keywords per cluster.

4. **LLM-based theme naming**
   - Sends keywords + sample texts to the LLM.
   - Replaces temporary labels with short, human-friendly theme names
     (e.g., “Work Pressure & Burnout”, “Slow Return to Routine”).

5. **Sentiment & anomaly detection**
   - Uses **VADER** to compute per-entry `sentiment`.
   - Builds a centered **3-day rolling mood** (`mood_3day`).
   - Computes detrended residuals with a 7-day rolling mean.
   - Marks anomalies using a z-score threshold (e.g. `is_anomaly` for emotional spikes).

6. **Temporal emotional drift**
   - Reuses embeddings to compute cosine similarity between consecutive days.
   - Derives `emotional_shift` and detects **life phase shifts** via a quantile threshold.

7. **Weekly cycle detection**
   - Aggregates average sentiment per weekday.
   - Detects “classic” patterns (e.g., early-week stress, weekend relief).

8. **Visualizations (saved under `outputs/charts/`)**
   - `timeline.png` — 30-day emotional journey with anomalies & phase-shift markers.
   - `radar.png` — radar chart summarizing emotional dimensions across weeks.
   - `motifs.png` — bubble plot of life themes (size = frequency).

9. **Final narrative**
   - Scans text for cues like crying, movement, and self-harm language.
   - Uses the LLM to generate a structured JSON with:
     - `macro_insight`
     - `predictive_insight`
     - `safety_notes`

10. **Final report (`outputs/final_report.json`)**
    - Combines:
      - themes + representative entries
      - temporal evolution by week
      - weekly pattern cycles
      - chart paths
      - narrative insights

---

## 3. Installation

### 3.1 Create environment

```bash
conda create -n life-pattern python=3.11
conda activate life-pattern
```

Or with `venv`:

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate  # Windows
```

### 3.2 Install dependencies

If you have a `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## 4. LLM Backend Configuration

Configure your LLM endpoint in `config/config.py`

- Ensure your local or remote LLM server is running.
- If using another provider (OpenAI, etc.), update:
  - `model`
  - `url`
  - request payload format in `life_pattern_generator.py` and `health-pipeline.py`.

---

## 5. Running the Diary Simulation

From the project root:

```bash
python -m data-generation.life_pattern_generator
```

This will:

- Call the LLM once per simulated day.
- Validate and post-process entries.
- Write the dataset to:

```text
data-generation/demo_data_2.json
```

You can also plug in your own JSON file matching the same schema.

---

## 6. Running the Analytics Pipeline

From the project root:

```bash
python health-pipeline.py
```

On completion, it writes:

- `outputs/final_report.json`
- `outputs/charts/timeline.png`
- `outputs/charts/radar.png`
- `outputs/charts/motifs.png`

---

## 7. Output Report Schema (`outputs/final_report.json`)

Example structure:

```json
{
  "themes": [
    {
      "theme_label": "Work Pressure & Burnout",
      "representative_entries": ["d_006", "d_008"],
      "keywords": ["pressure", "deadline", "stress"],
      "cluster_confidence": 0.91
    }
  ],
  "temporal_evolution": [
    {
      "week": 42,
      "dominant_theme": "Recovery & Stabilization",
      "mood_trend": "improving",
      "anomalies": ["2025-10-17"],
      "micro_insight": "Dominated by 'Recovery & Stabilization' with improving mood."
    }
  ],
  "pattern_cycles": {
    "weekly_cycle_detected": true,
    "description": "Classic weekly cycle: stress peaks early week, recovery toward weekend."
  },
  "motifs_graph": "outputs/charts/motifs.png",
  "timelines_visualization": "outputs/charts/timeline.png",
  "weekly_radar_chart": "outputs/charts/radar.png",
  "macro_insight": "...",
  "predictive_insight": "...",
  "safety_notes": ["...", "..."]
}
```

---

## 8. Design Rationale

This project is built to analyze emotional patterns from short, conversational diary entries generated over 30 days. 
Every major component was chosen to balance **accuracy**, **interpretability**, **local compute constraints**, and **psychological meaningfulness**.

### Multimodal Embeddings
1. The system uses the `sentence-transformers/all-MiniLM-L6-v2` (384-dim) model for all text and multimodal fusion (diary text + voice transcript + image captions). 
2. This embedding model is lightweight, extremely fast on CPU, and performs exceptionally well on short informal text—exactly the style found in diaries and voice notes. 
3. Heavier models or commercial APIs were intentionally avoided to eliminate cost, latency, and reliance on external services. 
4. MiniLM delivers strong semantic representation while keeping the pipeline entirely local and reproducible.

### Clustering for Life Themes
1. K-Means was selected as the primary clustering method due to its speed, determinism, and interpretability. T
2. To avoid subjective choices like elbow plots, the system automatically selects the optimal number of clusters (between 3 and 6) using silhouette score. 
3. This yields meaningful “life themes” without manual tuning.

### Theme Confidence Measurement
1. The coherence of each theme is computed using average pairwise cosine similarity within the cluster. 
2. This metric directly reflects how semantically tight the entries are and avoids misleading global scores. 
3. As a result, theme confidence (0.65–0.98) becomes a trustworthy signal of how well the data supported that theme.

### Temporal Phase Detection
1. Rather than training a sequential model, the project applies day-to-day cosine distance on the same MiniLM embeddings to detect emotional transitions. 
2. Large semantic jumps indicate potential life phase changes. An 85th-percentile threshold ensures that only meaningful shifts—like travel days, burnout events, or mood recoveries—are surfaced.

### Sentiment Analysis
1. For sentiment scoring, VADER was chosen because it is purpose-built for informal, spoken, and conversational text with slang, abbreviations, and emotional tone markers. 
2. It consistently outperforms general-purpose BERT sentiment models on this genre, making it ideal for diary entries and voice-style transcripts. 
3. Its compound score is stable, interpretable, and computationally cheap.

### Anomaly Detection
1. Emotional anomalies are detected using a 7-day rolling mean with detrended z-scores.
2. This removes local mood drift and highlights only genuinely significant emotional spikes (e.g., conflict, exhaustion, breakthroughs). 
3. The approach is statistically grounded, avoids overfitting on a small dataset, and remains interpretable even to non-technical readers.

### Weekly Cycle Identification
1. A simple but powerful weekly cycle model computes average sentiment for each day of the week. 
2. This captures recurring behavioral patterns (such as early-week stress or weekend emotional dips) that are especially relevant for psychological interpretation. 
3. The output is easy to understand and immediately actionable.

### Narrative Generation
1. The project uses a structured prompt to instruct the LLM to generate a compassionate, psychologist-style narrative summarizing the emotional journey.
2. A deterministic fallback version is included to ensure resilience if the LLM call fails. 
3. This guarantees dependable output while maintaining warmth and human tone in the final insights.

### Visualization Strategy
1. Charts are created using Matplotlib with custom styling.
2. This allows fine-grained control over colors, spacing, typography, and layout—producing calm, professional visuals.

---

## 9. Future Work & Project Philosophy

This repository is a **starting point** for multimodal emotional analytics. While the current pipeline is complete and functional, there are many opportunities for enhancement:
- Larger and domain-tuned embedding models  
- Hierarchical and dynamic clustering  
- Advanced temporal modeling with transformers  
- Probabilistic anomaly detection  
- Multilingual diary support  
- Interactive dashboards (e.g., Streamlit)  
- Additional psychological markers and safety checks  

The goal is to continually develop methods that decode real human emotional patterns with empathy, clarity, and scientific rigor.

Note: Pull requests, ideas, and improvements are welcome.

---
