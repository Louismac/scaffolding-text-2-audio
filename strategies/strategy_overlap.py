"""Overlapping Buffer Streaming Strategy (Section V-A).

Addresses Problem 1 (buffer quantization) by generating overlapping buffers
and retaining only the centre portion, reducing effective control latency
from B to B/S.
"""

import numpy as np
import time
from typing import List, Tuple, Optional

from .base import MusicGenBase, PerformanceMetrics
from .simulation import UserEvent, StrategySimulator


class OverlappingStreamingStrategy(MusicGenBase):
    """
    Section V-A: Overlapping Buffer Streaming (Stride-Based)
    Addresses: Problem 1 (Buffer quantization)

    Generate longer buffers for coherence, keep center portion for quality.

    Tradeoff controlled by keep_ratio:
    - Lower keep_ratio (e.g., 0.25) = more frequent control, needs faster generation
    - Higher keep_ratio (e.g., 0.75) = less frequent control, easier on generation

    Example with buffer_duration=4s, keep_ratio=0.5:
    - Generate 4s of audio (good coherence)
    - Keep middle 2s (avoid edge artifacts)
    - Control latency ≈ 2s
    - Requires generation to complete in <2s (Rg > 2x)
    """

    def __init__(self, model_name: str = "facebook/musicgen-small",
                 keep_ratio: float = 0.75,
                 shared_model: Optional[Tuple] = None):
        """
        Args:
            model_name: HuggingFace model identifier
            keep_ratio: Fraction of buffer to keep (0.25-1.0). Lower = more control, needs faster gen.
                       0.5 means generate 4s, keep middle 2s, control every 2s
            shared_model: Optional pre-loaded model tuple
        """
        super().__init__(model_name, shared_model=shared_model)
        self.keep_ratio = max(0.1, min(1.0, keep_ratio))  # Clamp to valid range
        # For backwards compatibility
        self.overlap_factor = int(1.0 / self.keep_ratio) if self.keep_ratio > 0 else 1

        # Overlap simulation state
        trim_each_side = (1.0 - self.keep_ratio) / 2
        self._center_start_ratio = trim_each_side
        self._center_end_ratio = 1.0 - trim_each_side
        self._overlap_crossfade_samples = int(0.1 * self.sample_rate)  # 100ms
        self._last_overlap_center: Optional[np.ndarray] = None

    def post_process_audio(self, audio):
        """Extract center portion and crossfade with previous center."""
        center_start = int(self._center_start_ratio * len(audio))
        center_end = int(self._center_end_ratio * len(audio))
        center_audio = audio[center_start:center_end].copy()

        if self._last_overlap_center is not None:
            fade_samples = min(
                self._overlap_crossfade_samples,
                len(self._last_overlap_center),
                len(center_audio)
            )
            if fade_samples > 0:
                fade_out = np.linspace(1, 0, fade_samples)
                fade_in = np.linspace(0, 1, fade_samples)
                center_audio[:fade_samples] = (
                    self._last_overlap_center[-fade_samples:] * fade_out +
                    center_audio[:fade_samples] * fade_in
                )

        self._last_overlap_center = center_audio.copy()
        return center_audio

    def get_playback_duration(self, buffer_duration):
        return buffer_duration * self.keep_ratio

    def reset_simulation_state(self):
        self._last_overlap_center = None

    def _crossfade(self, prev: np.ndarray, current: np.ndarray, fade_samples: int) -> np.ndarray:
        """Crossfade between two audio segments"""
        fade_out = np.linspace(1, 0, fade_samples)
        fade_in = np.linspace(0, 1, fade_samples)

        # Overlap the end of prev with start of current
        prev[-fade_samples:] *= fade_out
        current_copy = current.copy()
        current_copy[:fade_samples] *= fade_in
        current_copy[:fade_samples] += prev[-fade_samples:]

        return current_copy


def create_overlap_timeline() -> List[UserEvent]:
    """
    Timeline for Overlapping Streaming Strategy.
    Longer buffers with overlap for reduced effective latency.
    Latency = buffer_duration / overlap_factor.
    """
    return [
        UserEvent(0.0, "prompt_change", "ambient, sparse, calm, floating"),
        # Changes within overlap window
        UserEvent(3.0, "prompt_change", "ambient, adding subtle texture"),
        UserEvent(6.0, "prompt_change", "ambient, warmer, more presence"),
        UserEvent(9.0, "prompt_change", "ambient, rhythmic undercurrent"),
        UserEvent(12.0, "prompt_change", "ambient, building momentum"),
        UserEvent(15.0, "prompt_change", "ambient, fuller, richer"),
        # Sustained then wind down
        UserEvent(22.0, "prompt_change", "ambient, stripping back"),
        UserEvent(26.0, "prompt_change", "ambient, minimal, sparse"),
        UserEvent(30.0, "prompt_change", "ambient, fading, ending"),
    ]
