"""C3D engagement model (DAiSEE: boredom, engagement, confusion, frustration).

Optional at runtime: it needs PyTorch and a 111 MB checkpoint, so the LMS only
loads it when C3D_ENABLED=true and the file exists (see lms/services/focus.py).

* get_shared_model() loads ONE eval-mode model per process. Forward passes in
  eval()/no_grad() don't mutate weights or BatchNorm stats, so sessions can
  share it; a lock still serialises calls (one per 16 frames, so it's cheap).
* EmotionDetector holds the PER-SESSION rolling buffer of face crops. Once
  FRAMES_PER_CLIP crops are collected it scores the clip.

Preprocessing matches training (original_scripts/preprocess.py): crop the face
with 20 px padding, resize to 112x112, RGB, scale to [0, 1].
"""

from __future__ import annotations

import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

_current_dir = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = _current_dir / "checkpoints" / "best_model.pth"
FRAMES_PER_CLIP = 16
IMG_SIZE = 112
FACE_PAD = 20
EMOTIONS = ("boredom", "engagement", "confusion", "frustration")
_LFS_PREFIX = b"version https://git-lfs"

_shared = {}
_init_lock = threading.Lock()
_forward_lock = threading.Lock()


def checkpoint_status(path: str | Path) -> str | None:
    """Return None if the checkpoint looks usable, else a human-readable reason."""
    path = Path(path)
    if not path.is_file():
        return f"checkpoint not found at {path}"
    with path.open("rb") as fh:
        if fh.read(len(_LFS_PREFIX)) == _LFS_PREFIX:
            return f"{path} is a Git LFS pointer (run `git lfs pull`)"
    return None


def get_shared_model(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Lazily load and cache one C3D instance per (process, checkpoint path)."""
    key = str(model_path)
    if key not in _shared:
        with _init_lock:
            if key not in _shared:
                problem = checkpoint_status(model_path)
                if problem:
                    raise FileNotFoundError(problem)
                import torch

                from .c3d import C3D

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = C3D(num_classes=16)  # 4 emotions x 4 intensity levels
                model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
                model.to(device).eval()
                _shared[key] = (model, device)
    return _shared[key]


def crop_face(frame, box, img_size: int = IMG_SIZE):
    """Crop `box` (x, y, w, h) with padding; centre-crop when no face was found."""
    h, w = frame.shape[:2]
    if box is not None:
        x, y, fw, fh = box
        x1, y1 = max(0, x - FACE_PAD), max(0, y - FACE_PAD)
        x2, y2 = min(w, x + fw + FACE_PAD), min(h, y + fh + FACE_PAD)
        cropped = frame[y1:y2, x1:x2]
    else:
        side = min(h, w)
        cropped = frame[h // 2 - side // 2 : h // 2 + side // 2, w // 2 - side // 2 : w // 2 + side // 2]
    if cropped.size == 0:
        return np.zeros((img_size, img_size, 3), dtype=np.uint8)
    return cv2.resize(cropped, (img_size, img_size))


def label_state(scores: dict) -> str:
    b, e, c, f = (scores[k] for k in EMOTIONS)
    if e > 0.5 and b < 0.5:
        return "FOCUSED"
    if c > 0.6:
        return "CONFUSED"
    if f > 0.6:
        return "FRUSTRATED"
    if b > 0.6:
        return "BORED"
    return "NEUTRAL"


class EmotionDetector:
    def __init__(self, face_backend, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.face_backend = face_backend
        self.model_path = model_path
        self.buffer = deque(maxlen=FRAMES_PER_CLIP)
        self.scores = {k: 0.0 for k in EMOTIONS}

    def _infer(self, clip: np.ndarray) -> dict:
        import torch

        model, device = get_shared_model(self.model_path)
        tensor = torch.from_numpy(clip).unsqueeze(0).to(device)
        with _forward_lock, torch.no_grad():
            logits = model(tensor).view(4, 4)  # (emotion, intensity 0..3)
            presence = torch.softmax(logits, dim=1)[:, 2:].sum(dim=1)  # P(high or very high)
        return {k: float(v) for k, v in zip(EMOTIONS, presence, strict=True)}

    def process(self, frame) -> dict:
        box, _ = self.face_backend.face_box(frame)
        rgb = cv2.cvtColor(crop_face(frame, box), cv2.COLOR_BGR2RGB)
        self.buffer.append(rgb)
        if len(self.buffer) == FRAMES_PER_CLIP:
            clip = np.transpose(np.array(self.buffer), (3, 0, 1, 2)).astype(np.float32) / 255.0  # (C,T,H,W)
            self.scores = self._infer(clip)
        return {
            "ready": len(self.buffer) == FRAMES_PER_CLIP,
            "buffer_fill": len(self.buffer),
            "buffer_needed": FRAMES_PER_CLIP,
            "scores": self.scores,
            "state": label_state(self.scores),
        }
