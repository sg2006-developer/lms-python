"""Attention tracking service: per-user detectors, optional C3D engagement model.

Capability levels, picked at start-up from what is installed/configured:

1. disabled    - FOCUS_ENABLED=false or OpenCV missing -> /api/focus/analyze returns 503
2. face/eyes   - always available with opencv: is the learner looking, eyes open?
3. + engagement - C3D_ENABLED=true, torch installed and the checkpoint present:
                  adds boredom/engagement/confusion/frustration scores every 16 frames
"""

from __future__ import annotations

import base64
import binascii
import importlib.util
import logging
import threading
import time

import numpy as np

log = logging.getLogger(__name__)


class FocusUnavailable(RuntimeError):
    pass


class BadFrame(ValueError):
    pass


def decode_frame(data_url: str):
    """'data:image/jpeg;base64,...' (or bare base64) -> BGR ndarray."""
    import cv2

    if not isinstance(data_url, str) or not data_url:
        raise BadFrame("No image provided")
    encoded = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as e:
        raise BadFrame("Image is not valid base64") from e
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise BadFrame("Invalid image")
    return frame


class FocusService:
    def __init__(self, config: dict):
        self.enabled = bool(config.get("FOCUS_ENABLED", True))
        self.backend_pref = config.get("FOCUS_BACKEND", "auto")
        self.landmarker_model = config.get("FACE_LANDMARKER_MODEL")
        self.c3d_path = config.get("C3D_MODEL_PATH")
        self.ttl = config.get("FOCUS_SESSION_TTL", 600)
        self._sessions: dict[int, dict] = {}
        self._lock = threading.Lock()
        self.reason = None
        self.backend_name = None
        self.c3d_enabled = False
        self.c3d_reason = "disabled (set C3D_ENABLED=true)"

        if not self.enabled:
            self.reason = "focus tracking disabled by FOCUS_ENABLED=false"
            return
        if importlib.util.find_spec("cv2") is None:
            self.enabled = False
            self.reason = "opencv is not installed"
            return
        try:
            self.backend_name = self._new_backend().name
        except Exception as e:  # pragma: no cover - depends on native libs
            self.enabled = False
            self.reason = f"no face backend available: {e}"
            return

        if config.get("C3D_ENABLED"):
            self._init_c3d()

    def _init_c3d(self):
        if importlib.util.find_spec("torch") is None:
            self.c3d_reason = "torch is not installed (pip install -r requirements-ml.txt)"
            return
        from deep_learning.emotion_model import checkpoint_status

        problem = checkpoint_status(self.c3d_path)
        if problem:
            self.c3d_reason = problem
            return
        self.c3d_enabled = True
        self.c3d_reason = None

    def _new_backend(self):
        from deep_learning.focus_detector import make_backend

        return make_backend(self.backend_pref, self.landmarker_model)

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "backend": self.backend_name,
            "engagement_model": self.c3d_enabled,
            "reason": self.reason,
            "engagement_reason": self.c3d_reason,
            "active_sessions": len(self._sessions),
        }

    def _session(self, user_id: int) -> dict:
        now = time.time()
        with self._lock:
            for uid in [u for u, st in self._sessions.items() if u != user_id and now - st["last_used"] > self.ttl]:
                del self._sessions[uid]
            st = self._sessions.get(user_id)
            if st is None:
                backend = self._new_backend()
                emotion = None
                if self.c3d_enabled:
                    from deep_learning.emotion_model import EmotionDetector

                    emotion = EmotionDetector(self._new_backend(), self.c3d_path)
                st = {"focus": backend, "emotion": emotion, "lock": threading.Lock()}
                self._sessions[user_id] = st
            st["last_used"] = now
        return st

    def reset(self, user_id: int) -> None:
        with self._lock:
            self._sessions.pop(user_id, None)

    def analyze(self, user_id: int, frame) -> dict:
        if not self.enabled:
            raise FocusUnavailable(self.reason)
        st = self._session(user_id)
        # Native detectors aren't thread-safe: serialise per user (e.g. two tabs), not globally.
        with st["lock"]:
            focused, reason = st["focus"].process(frame)
            emotion = None
            if st["emotion"] is not None:
                try:
                    emotion = st["emotion"].process(frame)
                except Exception as e:
                    log.exception("C3D inference failed; disabling engagement model")
                    self.c3d_enabled = False
                    self.c3d_reason = f"inference failed: {e}"
                    st["emotion"] = None
        out = {
            "focused": bool(focused),
            "reason": reason,
            "backend": self.backend_name,
            "engagement_model": emotion is not None,
            "state": "FOCUSED" if focused else "NOT_FOCUSED",
            "scores": None,
            "buffer_fill": None,
            "buffer_needed": None,
        }
        if emotion is not None:
            out.update(
                state=emotion["state"],
                scores=emotion["scores"],
                buffer_fill=emotion["buffer_fill"],
                buffer_needed=emotion["buffer_needed"],
            )
        return out
