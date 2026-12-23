"""Lets the training scripts keep doing `from model import C3D, VideoTrainer, ...`.

The single source of truth is deep_learning/c3d.py (also used by the web app).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_learning.c3d import *  # noqa: E402,F401,F403
