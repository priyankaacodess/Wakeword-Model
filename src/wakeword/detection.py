from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict


@dataclass
class DetectionConfig:
    threshold: float = 0.5
    consecutive_hits: int = 2
    cooldown_seconds: float = 1.5


class WakeWordDetector:
    def __init__(self, config: DetectionConfig) -> None:
        self.config = config
        self._hits = 0
        self._last_trigger = 0.0

    def update(self, scores: Dict[str, float], key: str) -> bool:
        score = scores.get(key, 0.0)
        now = time.time()

        if now - self._last_trigger < self.config.cooldown_seconds:
            return False

        if score >= self.config.threshold:
            self._hits += 1
        else:
            self._hits = 0

        if self._hits >= self.config.consecutive_hits:
            self._hits = 0
            self._last_trigger = now
            return True

        return False
