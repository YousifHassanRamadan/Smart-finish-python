"""Smart Finish local AI service."""

import os
from pathlib import Path

# Keep model weights with this service instead of writing to the user's global HF cache.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "models"))
