"""Paths and settings, read from .env at the repo root."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ORACLE_USER = os.environ.get("ORACLE_USER", "dermaflow")
ORACLE_PASSWORD = os.environ.get("ORACLE_PASSWORD", "DermaFlow_local1")   # docker-compose.yml default
ORACLE_DSN = os.environ.get("ORACLE_DSN", "localhost:1522/FREEPDB1")

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
VAR_DIR = ROOT / "var"                 # derived files (Grad-CAM PNGs); git-ignored
GRADCAM_DIR = VAR_DIR / "gradcam"

DISCLAIMER = "Research/educational output only; not a diagnosis."
