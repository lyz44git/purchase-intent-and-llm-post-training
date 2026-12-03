"""Input and output locations. Each can be set with an environment variable."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("RETAILROCKET_EVENTS", REPO / "data_raw" / "retailrocket" / "events.csv"))
TMP = Path(os.environ.get("PURCHASE_INTENT_TMP", REPO / "tmp" / "purchase_intent"))
OUT = Path(os.environ.get("PURCHASE_INTENT_OUT", REPO / "results" / "purchase_intent"))
TMP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
