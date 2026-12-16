"""Shared project paths: live files remain untracked at the repository root."""
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
