import json
import random
import requests
from tqdm import tqdm
from config import config
from typing import List, Optional
from pydantic import ValidationError
from pydantic import BaseModel, Field
from datetime import datetime, timedelta


class DailyEntry(BaseModel):
    entry_id: str = Field(..., pattern=r"^d_\d{3}$")
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    text: str
    voice_transcript: str
    image_caption: Optional[str] = None
    location_city: Optional[str] = None


def day_state(day_index: int) -> dict:
    """
        Map a 0-based day index (0–29) to the character's high-level state
        for that day in the 30-day arc.

        Returns a dict with:
        - "overall_mood": coarse emotional label
        - "energy": qualitative energy level
        - "work_pressure": qualitative workload
        - "social": rough social engagement
        - "special_events": list of notable events (e.g. Bangalore trip, Pune wedding, burnout)
    """

    d = day_index + 1
    state = {
        "overall_mood": "neutral",
        "energy": "medium",
        "work_pressure": "normal",
        "social": "low",
        "special_events": [],
    }

    if 1 <= d <= 5:
        state["overall_mood"] = "okay"
        state["energy"] = "medium"
        state["work_pressure"] = "normal"
        state["social"] = "medium"

    if d in [6, 7]:
        state["overall_mood"] = "stressed"
        state["energy"] = "low"
        state["work_pressure"] = "very high"
        state["special_events"].append("crunch deadlines at work")

    if 8 <= d <= 12:
        state["overall_mood"] = "tired but functioning"
        state["energy"] = "low"
        state["work_pressure"] = "high"
        state["social"] = "medium"

    if 13 <= d <= 16:
        state["overall_mood"] = "busy but excited"
        state["energy"] = "medium"
        state["work_pressure"] = "high"
        state["social"] = "medium"
        state["special_events"].append("work trip to Bangalore")

    if d in [18, 19]:
        state["overall_mood"] = "happy but exhausted"
        state["energy"] = "low"
        state["work_pressure"] = "low"
        state["social"] = "high"
        state["special_events"].append("cousin's wedding in Pune")

    if 20 <= d <= 22:
        state["overall_mood"] = "burned out"
        state["energy"] = "very low"
        state["work_pressure"] = "very high"
        state["social"] = "very low"
        state["special_events"].append("argument with manager and mental health struggles")

    if 26 <= d <= 30:
        state["overall_mood"] = "recovering and cautiously hopeful"
        state["energy"] = "rising"
        state["work_pressure"] = "moderate"
        state["social"] = "medium"

    return state


def summarize_previous(entries: List[dict], k: int = 3) -> str:
    """
        Build a short, human-readable summary of the last `k` diary entries.

        Returns lines like `- YYYY-MM-DD: <truncated text>` joined by newlines,
        or a default message if no entries exist yet.
    """
    if not entries:
        return "None yet. This is the first entry."

    last = entries[-k:]
    lines = []
    for e in last:
        snippet = e["text"].replace("\n", " ")
        if len(snippet) > 140:
            snippet = snippet[:137] + "..."
        lines.append(f"- {e['date']}: {snippet}")
    return "\n".join(lines)


def random_daily_flavor() -> str:
    """
        Generate a short, natural-sounding daily status summary.

        Request:
            No input arguments.

        Returns:
            str: A single-line summary combining sleep quality, commute, weather,
            and one additional personal detail, sampled at random.
    """
    sleep_qualities = ["terrible", "restless", "okay", "pretty good", "great"]
    commutes = [
        "packed local train",
        "slow Ola cab in traffic",
        "auto ride through noisy streets",
        "quick walk to a nearby cafe",
        "WFH in pajamas",
    ]
    weathers = [
        "humid and sticky",
        "unexpected rain",
        "surprisingly pleasant",
        "hot and dusty",
        "cool evening breeze",
    ]
    extras = [
        "ordered in from a new place",
        "cooked something simple at home",
        "skipped lunch by accident",
        "had coffee with a colleague",
        "ignored most notifications all day",
    ]

    sleep = random.choice(sleep_qualities)
    commute = random.choice(commutes)
    weather = random.choice(weathers)
    extra = random.choice(extras)

    return (
        f"Sleep last night: {sleep}. Commute: {commute}. "
        f"Weather: {weather}. Extra detail: {extra}."
    )


def postprocess_nulls(entry_dict: dict, null_prob: float = 0.3) -> dict:
    """
        Simulate real-world missing data by randomly nulling optional fields, while
        preserving non-null location values on Bangalore/Pune travel days.

        Request:
            entry_dict (dict): A single diary entry dictionary matching the DailyEntry schema.
            null_prob (float): Probability in [0, 1] of nulling eligible fields (default: 0.3).

        Returns:
            dict: The same entry dictionary with some image_caption and location_city
            values potentially set to None based on the configured probability.
    """
    # image_caption
    if entry_dict.get("image_caption") is not None:
        if random.random() < null_prob:
            entry_dict["image_caption"] = None

    # location_city: keep non-null during key travel days; otherwise allow null sometimes
    travel_cities = {"Bangalore", "Pune"}
    if entry_dict.get("location_city") not in travel_cities:
        if random.random() < null_prob:
            entry_dict["location_city"] = None

    return entry_dict


def generate_dataset() -> List[dict]:
    """
        Generate a 30-day diary dataset.

        Request:
            No input arguments.

        Returns:
            List[dict]: A list of 30 validated diary entry dictionaries, each produced
            via an LLM call, post-processed for realistic nulls and populated with
            fallback entries on repeated parse/validation failures.
    """
    start_date = datetime(2025, 10, 1)
    entries: List[dict] = []
    total_entries = 30

    base_arc_prompt = """
    You are generating a 30-day sequence of personal diary + voice-note entries
    for a 29-year-old professional living in Mumbai.
    
    High-level life arc to respect:
    - Week 1: Normal busy life, some fun on weekend.
    - Week 2: Work pressure starts building, small wins, Friday drinks.
    - Week 3: Work trip to Bangalore (disruption), wedding in Pune on weekend → exhausted.
    - Week 4: Big emotional low after argument with manager → burnout → slow recovery.
    - The story should end on a cautiously hopeful note.
    
    Global style rules (apply every day):
    - Real human language: sarcasm, short entries, rants, "meh" days, excitement, vulnerability.
    - Vary length a lot: some days only 1 short sentence, some days 3–4 sentences.
    - Avoid repeating the same metaphors, jokes, or phrases across days.
      If they show up in the recent history, do NOT reuse them (e.g. don't keep saying
      "deadlines are like my ex", "back to the grind", "drowning in emails", etc.).
    - Voice transcript should sound spoken, messy, and more emotional than the text.
    - Image caption: sometimes present, sometimes null. Aim for about 70% present / 30% null.
    - Location city: usually "Mumbai", but during trips use "Bangalore" or "Pune" when appropriate.
    - Maintain narrative continuity from previous days, but make each day feel distinct.
    """

    for i in tqdm(range(total_entries), desc="Generating entries", unit="day", ncols=100, colour="green"):
        current_date = start_date + timedelta(days=i)
        date_str = current_date.strftime("%Y-%m-%d")
        weekday = current_date.strftime("%A")

        state = day_state(i)
        history_summary = summarize_previous(entries, k=3)
        flavor = random_daily_flavor()

        story_prompt = f"""
        {base_arc_prompt}
        
        Recent history (for context only, do NOT rewrite, just continue logically):
        {history_summary}
        
        Today is {weekday}, {date_str} (day {i+1}/30).
        
        Day-specific state:
        - Overall mood: {state['overall_mood']}
        - Energy level: {state['energy']}
        - Work pressure: {state['work_pressure']}
        - Social / personal life: {state['social']}
        - Special events today: {', '.join(state['special_events']) if state['special_events'] else 'none'}
        
        Extra daily flavor (you should naturally incorporate some of this, but not list it explicitly):
        {flavor}
        
        Content rules for THIS day:
        - Make the diary text consistent with the arc and day-specific state.
        - Do not contradict the recent history.
        - Avoid copy-pasting earlier wording; keep metaphors, complaints, and jokes fresh.
        - Some days can be "meh"/uneventful; that's fine, but still write them differently.
        
        Generate ONLY valid JSON for THIS day in exactly this format:
        
        {{
          "entry_id": "d_{str(i+1).zfill(3)}",
          "date": "{date_str}",
          "text": "...",
          "voice_transcript": "...",
          "image_caption": "..." OR null,
          "location_city": "Mumbai" OR "Bangalore" OR "Pune" OR null
        }}
        
        This example shows the JSON structure ONLY.
        Do NOT copy its wording, tone, or content. Do NOT add comments, markdown, or extra text.
        Return a single JSON object, nothing else.
        """

        for attempt in range(5):  # retry up to 5 times
            try:
                payload = {
                    "model": config.model,
                    "messages": [{"role": "user", "content": story_prompt}],
                    "options": {
                        "temperature": 1.0,  # a bit higher for more variety
                        "top_p": 0.95,
                    },
                    "think": False,
                    "stream": False,
                }
                response = requests.post(
                    url=config.url, headers=config.headers, json=payload
                ).json()
                raw = response["message"]["content"].strip()

                # Clean common wrappers
                if raw.startswith("```json"):
                    raw = raw[7:]
                if raw.startswith("```"):
                    raw = raw[3:]
                if raw.endswith("```"):
                    raw = raw[:-3]
                raw = raw.strip()

                data = json.loads(raw)
                entry = DailyEntry(**data)  # validates structure
                entry_dict = entry.model_dump()
                entry_dict = postprocess_nulls(entry_dict, null_prob=0.3)

                entries.append(entry_dict)
                print(f"Success {date_str} - {entry_dict['text'][:50]}...")
                break

            except (json.JSONDecodeError, ValidationError, Exception) as e:
                print(f"Attempt {attempt + 1} failed for {date_str}: {e}")
                if attempt == 4:
                    tqdm.write(
                        f"⚠ Failed after 5 attempts for {date_str}. Using fallback."
                    )
                    fallback = {
                        "entry_id": f"d_{str(i + 1).zfill(3)}",
                        "date": date_str,
                        "text": "Rough day, too tired to write properly.",
                        "voice_transcript": "Brain not working.",
                        "image_caption": None,
                        "location_city": "Mumbai",
                    }
                    entries.append(fallback)

    return entries


if __name__ == "__main__":
    print("Generating 30 days of data")
    dataset = generate_dataset()

    # Adjust this path if you run the script from a different folder
    with open("./data-generation/demo_chatgpt.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print("Done! File saved successfully..........")
