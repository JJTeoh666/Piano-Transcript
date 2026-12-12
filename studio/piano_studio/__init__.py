"""Piano Notes Studio: desktop app around the piano_ml transcription and sheet-music code."""

import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent.parent  # studio/
PROJECT = STUDIO.parent  # repository root, holds piano_ml/ and checkpoints/
WEB_DIST = STUDIO / "web" / "dist"
APP_NAME = "Piano Notes Studio"
VERSION = "1.0.0"

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
