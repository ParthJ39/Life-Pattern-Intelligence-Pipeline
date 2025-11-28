from pathlib import Path


model="<model-name>"
url = "<llm-endpoint>"
headers={}


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data-generation"

MOTIFS_DIR = PROJECT_ROOT / "outputs" / "charts" / "motifs.png"
TIMELINE_DIR = PROJECT_ROOT / "outputs" / "charts" / "timeline.png"
RADAR_DIR = PROJECT_ROOT / "outputs" / "charts" / "radar.png"