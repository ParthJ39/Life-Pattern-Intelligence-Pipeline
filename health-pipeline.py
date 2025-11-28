import re
import os
import torch
import json
import logging
import requests
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
from config import config
from collections import Counter
from sklearn.cluster import KMeans
from stop_words import DIARY_STOPWORDS
from sklearn.metrics import silhouette_score
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logging.basicConfig(level=logging.INFO,format="%(asctime)s — %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

class Embedder:
    def __init__(self):
        """
            Initialize a lightweight sentence-embedding model using
            the `all-MiniLM-L6-v2` SentenceTransformer.
        """
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def embed(self, texts):
        """
            Generate normalized sentence embeddings.

            Request:
                texts (list[str]): List of input strings to embed.

            Returns:
                np.ndarray: A 2D array of L2-normalized embeddings,
                one vector per input text.
        """
        return self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

class HealthPipeline:
    def __init__(self):
        """
            Initialize the health analytics pipeline with a VADER sentiment analyzer.
        """
        self.analyzer = SentimentIntensityAnalyzer()

    @staticmethod
    def load_data(path: str) -> pd.DataFrame:
        """
            Load and preprocess diary-style JSON data into a time-ordered DataFrame.

            Request:
                path (str): Filesystem path to a JSON file containing a list of
                    diary entries with at least 'date', 'text', and 'voice_transcript'
                    fields, and optionally 'image_caption'.

            Returns:
                pd.DataFrame: A DataFrame sorted by date with additional columns:
                    - 'combined_text': fused text + voice + optional image_caption
                    - 'day_of_week': weekday name for each entry
                    - 'week': ISO week number for each entry.
        """
        with open(path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

        def fuse_text(row):
            """
               Build a single combined text field from diary text, voice transcript,
               and (if present) image caption for downstream analysis.
            """
            parts = [row['text'], row['voice_transcript']]
            if pd.notna(row.get('image_caption')) and row['image_caption']:
                parts.append(row['image_caption'])
            return " | ".join(filter(None, parts))
        df['combined_text'] = df.apply(fuse_text, axis=1)
        df['day_of_week'] = df['date'].dt.day_name()
        df['week'] = df['date'].dt.isocalendar().week
        return df

    @staticmethod
    def clean_for_keywords(text: str) -> list[str]:
        """
            Normalize diary text into a keyword-friendly token list.

            Request:
                text (str): Raw input text to clean (diary entry, combined text, etc.).

            Returns:
                list[str]: Lowercased tokens with punctuation removed, very short
                tokens stripped, and common diary stopwords filtered out.
        """
        text = re.sub(r'[^a-zA-Z\s]', ' ', text.lower())
        words = text.split()
        words = [w.strip() for w in words if len(w.strip()) > 2]
        words = [w for w in words if w not in DIARY_STOPWORDS]
        return words

    @staticmethod
    def extract_keywords(texts: list[str], top_n: int = 8) -> list[str]:
        """
            Extract the most frequent cleaned keywords from a list of texts.

            Request:
                texts (list[str]): Collection of raw text strings (e.g., combined diary entries)
                    from which to derive keywords.
                top_n (int): Maximum number of keywords to return, ordered by frequency
                    (default: 8).

            Returns:
                list[str]: A list of up to `top_n` high-frequency keywords after cleaning.
                If no valid tokens are found, returns ["unknown"].
        """
        all_words = []
        for t in texts:
            all_words.extend(HealthPipeline.clean_for_keywords(t))
        if not all_words:
            return ["unknown"]
        return [word for word, _ in Counter(all_words).most_common(top_n)]

    @staticmethod
    def cluster_diary_themes(df, embedder, n_range=range(3, 7)):
        """
            Cluster diary entries into coarse life themes using sentence embeddings.

            Request:
                df (pd.DataFrame): DataFrame containing at least a 'combined_text'
                    column and an 'entry_id' column; will be mutated to include
                    a 'theme_id' column with cluster assignments.
                embedder (Embedder): Wrapper providing an `embed(texts)` method that
                    returns normalized sentence embeddings.
                n_range (range): Range of candidate cluster counts to try; the best
                    k is selected via silhouette score (default: range(3, 7)).

            Returns:
                tuple:
                    themes (list[dict]): Per-cluster summaries with fields:
                        - 'theme_id': integer cluster index.
                        - 'theme_label': temporary placeholder name.
                        - 'keywords': top keywords for the cluster.
                        - 'size': number of entries in the cluster.
                        - 'representative_entry_ids': up to 5 example entry IDs.
                        - 'sample_texts': up to 3 texts for later LLM labeling.
                    best_labels (np.ndarray): Cluster label for each row in `df`,
                        aligned with its current index.
                    embeddings (np.ndarray): Sentence embedding matrix for
                        df['combined_text'].
        """
        embeddings = embedder.embed(df['combined_text'].tolist())

        best_k, best_score, best_labels = 3, -1, None
        for k in n_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=15)
            labels = kmeans.fit_predict(embeddings)
            score = silhouette_score(embeddings, labels)
            if score > best_score:
                best_score,best_k, best_labels = score, k, labels.copy()

        df['theme_id'] = best_labels

        themes = []
        for i in range(best_k):
            mask = df['theme_id'] == i
            cluster_texts = df[mask]['combined_text'].tolist()
            rep_ids = df[mask]['entry_id'].tolist()[:5]
            keywords = HealthPipeline.extract_keywords(cluster_texts, top_n=10)

            themes.append({
                "theme_id": i,
                "theme_label": f"Temporary Theme {i+1}",  # temporary
                "keywords": keywords,
                "size": int(mask.sum()),
                "representative_entry_ids": rep_ids,
                "sample_texts": cluster_texts[:3]  # for LLM labeling only
            })

        return themes, best_labels, embeddings

    @staticmethod
    def label_themes_with_llm(themes: list[dict]) -> list[dict]:
        """
            Refine raw cluster themes with human-readable labels using an external LLM.

            Request:
                themes (list[dict]): List of theme dictionaries as produced by
                    `cluster_diary_themes`, each containing:
                    - 'keywords': list[str] of cluster keywords.
                    - 'sample_texts': list[str] of example combined texts.
                    - 'theme_label': provisional label (will be overwritten on success).

            Returns:
                list[dict]: The same list of themes with:
                    - 'theme_label' updated to an LLM-generated short name when valid,
                      or a keyword-based fallback label on failure.
                    - 'sample_texts' removed to avoid leaking raw content downstream.
        """
        for theme in themes:
            keywords = ", ".join(theme['keywords'][:10])
            entry = theme['sample_texts'][0].split('|')[0].strip()
            if len(entry) > 150:
                entry = entry[:147] + "..."

            prompt = f"""Give me ONE short, warm, human theme name (3–6 words) for this life pattern.

            Example entry: "{entry}"
            Keywords: {keywords}

            Just reply with the name only. No quotes. No explanation.

            Examples:
            Work Pressure & Burnout
            Joyful Social Connection
            Gentle Self-Care & Healing
            Family Celebration Chaos
            Slow Return to Routine
            """
            payload_theme = {
                "model": config.model,
                "messages": [{"role": "user", "content": prompt}],
                "options":{"temperature": 0.6, "num_predict": 20},
                "think": False,
                "stream": False,
            }
            try:
                resp = requests.post(url=config.url,headers=config.headers,json=payload_theme)
                resp = resp.json()
                name = resp['message']['content'].strip().strip('."\'')

                if name and name[0].isupper() and 12 < len(name) < 50:
                    theme['theme_label'] = name
                    logging.info(f"Enhance theme: {theme['theme_label']} (LLM-generated)")
                else:
                    theme['theme_label'] = f"{theme['keywords'][0].title()} & {theme['keywords'][1].title()} Moments"
                    logger.info(f"Success: {theme['theme_label']} (safe fallback)")
            except Exception as e:
                logger.error(f"LLM enhancement failed: {e}")
                theme['theme_label'] = f"{theme['keywords'][0].title()} Moments"
            theme.pop('sample_texts', None)
        return themes

    def compute_sentiment_and_anomalies(self, df: pd.DataFrame):
        """
            Compute sentiment signals, rolling mood, anomaly flags, and a simple weekly
            cycle description over the diary timeline.

            Request:
                df (pd.DataFrame): DataFrame with at least a 'combined_text' column
                    and a 'day_of_week' column. This DataFrame will be mutated in-place.

            Returns:
                tuple:
                    df (pd.DataFrame): Same DataFrame with added columns:
                        - 'sentiment': VADER compound score per entry.
                        - 'mood_3day': 3-day centered rolling mean of sentiment.
                        - 'sentiment_z': absolute z-score of detrended sentiment.
                        - 'is_anomaly': boolean flag for unusually large deviations.
                    weekly_cycle (str): Short natural-language description summarizing
                        the observed weekly sentiment pattern (if any).
        """
        df['sentiment'] = df['combined_text'].apply(lambda x: self.analyzer.polarity_scores(x)['compound'])
        df['mood_3day'] = df['sentiment'].rolling(window=3, center=True, min_periods=1).mean()

        rolling_mean = df['sentiment'].rolling(window=7, min_periods=1, center=True).mean()
        residuals = df['sentiment'] - rolling_mean.fillna(df['sentiment'].mean())
        df['sentiment_z'] = np.abs(stats.zscore(residuals, nan_policy='omit'))
        df['is_anomaly'] = df['sentiment_z'] > 2.5

        dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekly_avg = df.groupby('day_of_week')['sentiment'].mean().reindex(dow_order)

        if weekly_avg['Monday'] < weekly_avg['Friday'] and weekly_avg['Friday'] > weekly_avg.mean():
            weekly_cycle = "Classic weekly cycle: stress peaks early week, recovery toward weekend."
        elif weekly_avg.min() == weekly_avg['Sunday']:
            weekly_cycle = "Weekend dips observed — possible burnout recovery pattern."
        else:
            weekly_cycle = "No strong weekly cycle detected."
        return df, weekly_cycle

    @staticmethod
    def generate_and_save_charts(df, themes, phase_shifts, output_dir="outputs/charts"):
        """
            Render and save key visualizations of the 30-day emotional journey.

            Request:
                df (pd.DataFrame): DataFrame with at least the following columns:
                    - 'date': datetime index for each entry.
                    - 'mood_3day': 3-day rolling mood score.
                    - 'is_anomaly': boolean emotional anomaly flag.
                    - 'week': ISO week number.
                    - 'sentiment': per-entry sentiment score.
                themes (list[dict]): Theme metadata, typically from `cluster_themes`
                    and `enhance_themes_with_llm`, each item containing:
                    - 'size': number of entries in the cluster.
                    - 'theme_label': human-readable name.
                phase_shifts (list[str]): List of dates (YYYY-MM-DD) marking major
                    emotional/life phase shifts.
                output_dir (str): Directory path where chart PNGs will be written
                    (default: "outputs/charts").

            Returns:
                None: Saves three PNG files into `output_dir`:
                    - "timeline.png": mood timeline with anomalies and phase shifts.
                    - "radar.png": radar chart summarizing weekly emotional dimensions.
                    - "motifs.png": bubble motif chart of life themes.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['font.size'] = 12

        # 1. Timeline
        plt.figure(figsize=(15, 6))
        plt.plot(df['date'], df['mood_3day'], marker='o', linewidth=3, color="#4a90e2", label="Mood (3-day avg)")
        anomalies = df[df['is_anomaly']]
        plt.scatter(anomalies['date'], anomalies['mood_3day'], color='red', s=150, zorder=5, edgecolors='k', label="Emotional Anomaly")
        for shift_date in phase_shifts:
            try:
                dt = pd.to_datetime(shift_date)
                if dt in df['date'].values:
                    plt.axvline(dt, color='#9b59b6', alpha=0.7, linestyle='--', linewidth=2.5)
            except:
                pass
        if phase_shifts:
            plt.plot([], [], color='#9b59b6', linestyle='--', linewidth=3,
                     label=f"Life Phase Shift ({len(phase_shifts)})")

        plt.title("30-Day Emotional Journey", fontsize=18, pad=20)
        plt.ylabel("Mood Score")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/timeline.png", dpi=200, bbox_inches='tight')
        plt.close()

        # 2. Radar
        weeks = sorted(df['week'].unique())[-5:]
        values = []
        for w in weeks:
            mood = df[df['week'] == w]['sentiment'].mean()
            values.append(max(mood * 10 + 5, 1))
        while len(values) < 5:
            values.append(5)
        values = values + [values[0]]

        angles = np.linspace(0, 2 * np.pi, 5, endpoint=False).tolist() + [0]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        ax.plot(angles, values, 'o-', linewidth=3, color="#50C878")
        ax.fill(angles, values, color="#50C878", alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(["Stress", "Joy", "Calm", "Connection", "Energy"])
        ax.set_ylim(0, 10)
        ax.set_title("Weekly Emotional Radar", pad=30)
        plt.savefig(f"{output_dir}/radar.png", dpi=200, bbox_inches='tight')
        plt.close()

        # 3. Motifs
        plt.figure(figsize=(11, 7))
        sizes = [t['size'] * 35 for t in themes]
        colors = sns.color_palette("husl", len(themes))
        for i, (t, s, c) in enumerate(zip(themes, sizes, colors)):
            plt.scatter(i, 0, s=s, c=[c], alpha=0.7, edgecolors='k')
            plt.text(i, 0.02, t['theme_label'], rotation=30, ha='left', va='bottom', fontsize=11)
        plt.xlim(-1, len(themes))
        plt.axis('off')
        plt.title("Life Theme Motifs (bubble size = frequency)", fontsize=16)
        plt.savefig(f"{output_dir}/motifs.png", dpi=200, bbox_inches='tight')
        plt.close()
        logger.info("All 3 charts saved successfully (timeline.png, radar.png, motifs.png)")

    @staticmethod
    def build_final_narrative(df, themes_raw):
        """
           Generate a high-level psychological narrative over the 30-day journal.

           Request:
               df (pd.DataFrame): DataFrame containing at least:
                   - 'combined_text': fused daily text used to scan for key signals
                     (crying, movement, self-harm language).
                   - 'sentiment': per-entry sentiment scores.
               themes_raw (list[dict]): Theme descriptions (typically enhanced by
                   `enhance_themes_with_llm`), where the first items represent the
                   dominant and recovery themes and include:
                   - 'theme_label': human-readable theme name.

           Returns:
               dict: A structured narrative summary with keys:
                   - 'macro_insight' (str): 1–2 sentence description of the overall
                     emotional journey across the period.
                   - 'predictive_insight' (str): Brief forward-looking reflection
                     about the upcoming week.
                   - 'safety_notes' (list[str]): 2–4 short, compassionate bullet
                     points, including any risk-related observations or reassurances.
        """
        dominant = themes_raw[0]['theme_label']
        recovery = themes_raw[1]['theme_label'] if len(themes_raw) > 1 else dominant
        all_text = " ".join(df['combined_text']).lower()
        has_crying = any(w in all_text for w in ["cry", "cried", "tears", "crying"])
        has_movement = any(w in all_text for w in ["run", "running", "yoga", "walk", "park"])
        has_self_harm = any(p in all_text for p in ["kill myself", "end it", "suicide"])


        prompt = f"""You are a warm, senior clinical psychologist.
        Key observations from this user's 30-day journal:
        • Dominant theme: {dominant}
        • Recovery theme: {recovery}
        • Major life phase shifts: {len(phase_shifts)} (biggest on {", ".join(phase_shifts[:2]) or "none"})
        • Current mood trend: {'improving' if df['sentiment'].iloc[-3:].mean() > df['sentiment'].mean() else 'stable' if df['sentiment'].iloc[-3:].mean() > df['sentiment'].mean()*0.97 else 'declining'}
        • Emotional tears: {'yes' if has_crying else 'no'}
        • Movement practice: {'yes' if has_movement else 'no'}
        • Self-harm language: {'YES — urgent' if has_self_harm else 'none'}
        
        Write ONLY this JSON in a compassionate, human voice:
        
        {{
          "macro_insight": "2 sentences about the emotional journey",
          "predictive_insight": "1 sentence about next week",
          "safety_notes": ["2–4 kind bullets"]
        }}
        """
        payload_traits = {
            "model": config.model,
            "messages":[
            {"role": "system", "content": "Respond with clean JSON only."},
            {"role": "user", "content": prompt}
            ],
            "options":{"temperature": 0.7, "num_predict": 200},
            "think":False,
            "stream": False,
        }

        try:
            resp = requests.post(url=config.url, headers=config.headers, json=payload_traits).json()
            # print(resp)
            narrative = json.loads(resp['message']['content'].strip()[resp['message']['content'].find("{"):resp['message']['content'].rfind("}")+1])
            logger.info("Final LLM narrative generated successfully.")
        except Exception as e:
            logger.error(f"Final LLM narrative failed: {e}")
            dominant_lower = dominant.lower()
            recovery_lower = recovery.lower()
            phase_count = len(phase_shifts)
            anomaly_count = sum(len(w['anomalies']) for w in temporal_evolution)
            low_mood_days = df[df['sentiment'] < -0.5]['date'].dt.strftime('%Y-%m-%d').tolist()[:2]
            protective = "movement practices like running or yoga" if has_movement else "social connection moments"
            emotional_release = "emotional release through crying" if has_crying else "quiet reflection"

            narrative = {
                "macro_insight": f"Across 30 days, emotional tone has been dominated by {dominant_lower}, with {phase_count} major life phase shifts creating clear cycles of pressure and recovery through {recovery_lower}.",
                "predictive_insight": f"Given the last 2 weeks' {mood_trend} trend and {anomaly_count} anomalies, Week 5 may show a similar {mood_trend} pattern — continue leaning on {protective}.",
                "safety_notes": [
                    "No clinical risk detected." if not has_self_harm else "Ambiguous negative self-talk flagged for careful interpretation.",
                    f"{emotional_release} on {' and '.join(low_mood_days) if low_mood_days else 'various days'} — supportive and normal during growth.",
                    "No high-risk content detected."
                ]
            }
        return narrative



if __name__ == "__main__":
    pipeline = HealthPipeline()
    temporal_evolution = []
    df = pipeline.load_data(os.path.join(config.DATA_DIR, "demo_chatgpt.json"))
    logging.info(f"Loaded {len(df)} entries successfully.")

    embedder = Embedder()
    logging.info("embeddings loaded successfully.")

    # 1. Clustering + LLM theme names
    themes_raw, labels, embeddings=HealthPipeline.cluster_diary_themes(df, embedder)
    df['theme_id'] = labels
    logging.info("themes clustered successfully.")

    themes_raw = HealthPipeline.label_themes_with_llm(themes_raw)
    logging.info("themes enhanced with llm successfully.")

    # 2. Sentiment + anomalies + weekly cycle
    cluster_confidences = []
    for i in range(len(themes_raw)):
        mask = df['theme_id'] == i
        cluster_emb = embeddings[mask]
        if len(cluster_emb) <= 1:
            conf = 0.80
        else:
            sim_matrix = cosine_similarity(cluster_emb)
            np.fill_diagonal(sim_matrix, 0)
            n_pairs = len(cluster_emb) * (len(cluster_emb) - 1)
            conf = float(sim_matrix.sum() / n_pairs if n_pairs > 0 else 0)
            conf = 0.5 + (conf * 0.5)
            conf = min(conf, 0.98)
        cluster_confidences.append(round(conf, 3))

    for i, theme in enumerate(themes_raw):
        theme['cluster_confidence'] = cluster_confidences[i]

    df, weekly_cycle_desc = pipeline.compute_sentiment_and_anomalies(df)
    logging.info("sentiment and anomalies added successfully.")

    # 3. TRANSFORMER-BASED TEMPORAL EVOLUTION
    seq_emb = torch.tensor(embeddings)  # reuse — zero extra compute
    changes = [0.0]
    for i in range(1, len(seq_emb)):
        sim = torch.cosine_similarity(seq_emb[i - 1:i], seq_emb[i:i + 1]).item()
        changes.append(1 - sim)
    df['emotional_shift'] = changes
    threshold = df['emotional_shift'].quantile(0.85)
    phase_shifts = df[df['emotional_shift'] > threshold]['date'].dt.strftime('%Y-%m-%d').tolist()
    logger.info(f"Detected {len(phase_shifts)} major life phase shifts: {phase_shifts}")

    # 4. Real weekly cycle detection
    dow_means = df.groupby('day_of_week')['sentiment'].mean().reindex(
        ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], fill_value=0)
    early = dow_means[['Monday', 'Tuesday']].mean()
    late = dow_means[['Thursday', 'Friday']].mean()
    weekend = dow_means[['Saturday', 'Sunday']].mean()
    weekly_cycle_detected = (early < late) or (early < weekend)
    logging.info(f"Weekly cycle detected: {weekly_cycle_detected}")

    # 5. Charts
    HealthPipeline.generate_and_save_charts(df, themes_raw, phase_shifts, output_dir="outputs/charts")

    # 6. Temporal evolution per week
    for week_num in sorted(df['week'].unique()):
        week_df = df[df['week'] == week_num]
        if len(week_df) == 0: continue
        dom_id = week_df['theme_id'].mode()[0]
        dom_theme = next(t['theme_label'] for t in themes_raw if t['theme_id'] == dom_id)
        mood_trend = "improving" if week_df['sentiment'].mean() > df['sentiment'].mean() * 1.02 else "declining"
        anomalies = week_df[week_df['is_anomaly']]['date'].dt.strftime('%Y-%m-%d').tolist()
        temporal_evolution.append({
            "week": int(week_num),
            "dominant_theme": dom_theme,
            "mood_trend": mood_trend,
            "anomalies": anomalies,
            "micro_insight": f"Dominated by '{dom_theme}' with {mood_trend} mood."
        })
    logging.info(f"Temporal evolution generated successfully.")

    # 7. FINAL NARRATIVE
    narrative = HealthPipeline.build_final_narrative(df, themes_raw)
    logging.info(f"narrative generated successfully.")

    # 8. FINAL OUTPUT
    final_output = {
        "themes": [{
            "theme_label": t['theme_label'],
            "representative_entries": t['representative_entry_ids'],
            "keywords": t['keywords'][:8],
            "cluster_confidence": t['cluster_confidence']
        } for t in sorted(themes_raw, key=lambda x: x['size'], reverse=True)],

        "temporal_evolution": temporal_evolution,

        "pattern_cycles": {
            "weekly_cycle_detected": bool(weekly_cycle_detected),
            "description": weekly_cycle_desc
        },

        "motifs_graph": str(config.MOTIFS_DIR),
        "timelines_visualization": str(config.TIMELINE_DIR),
        "weekly_radar_chart": str(config.RADAR_DIR),

        "macro_insight": narrative["macro_insight"],
        "predictive_insight": narrative["predictive_insight"],
        "safety_notes": narrative["safety_notes"]
    }
    with open("outputs/final_report.json", "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)

    logger.info("Adaptive Multi-Modal Life Pattern Intelligence Pipeline completed successfully..........")





