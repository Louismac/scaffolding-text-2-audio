"""Loop-Based Generation Strategy (Section IV-B).

Addresses Problem 2 (non-real-time generation) by repeating the current buffer
while the next variation is being generated.
"""

import numpy as np
import time
from typing import List, Tuple, Optional

from .base import MusicGenBase, PerformanceMetrics
from .simulation import UserEvent, StrategySimulator


class LoopBasedStrategy(MusicGenBase):
    """
    Section IV-B: Loop-Based Generation
    Addresses: Problem 2 (Non-real-time generation)

    Generate material designed for seamless looping. Repeat current buffer
    while generating next variation.
    """

    def handle_generation_event(self, event, pre_generated, buffer_duration, generation_time_override=None):
        if event.action == "set_params":
            prompt = event.payload.get("prompt", "ambient")
            buf_size = event.payload.get("buffer_size", buffer_duration)
            if generation_time_override is not None:
                time.sleep(generation_time_override)
                return None
            audio, _ = self.generate_buffer(prompt, buf_size)
            return audio
        return super().handle_generation_event(event, pre_generated, buffer_duration, generation_time_override)

    def _apply_loop_fade(self, audio: np.ndarray, fade_samples: int) -> np.ndarray:
        """Apply crossfade at boundaries for seamless looping"""
        fade_in = np.linspace(0, 1, fade_samples)
        fade_out = np.linspace(1, 0, fade_samples)

        audio[:fade_samples] *= fade_in
        audio[-fade_samples:] *= fade_out

        return audio


def create_loop_timeline() -> List[UserEvent]:
    """
    Timeline for Loop Strategy.
    User has prompt, temperature, and buffer_size controls.
    Audio loops current buffer until new generation completes.
    """
    return [
        UserEvent(0.0, "set_params", {
            "prompt": "ambient electronic, calm, minimal",
            "temperature": 1.0,
            "buffer_size": 4.0
        }),
        # Change prompt - loops previous while generating
        UserEvent(10.0, "set_params", {
            "prompt": "ambient electronic, intense, driving",
            "temperature": 1.0,
            "buffer_size": 4.0
        }),
        # Change temperature mid-performance
        UserEvent(18.0, "set_params", {
            "prompt": "ambient electronic, intense, driving",
            "temperature": 1.5,
            "buffer_size": 4.0
        }),
        # Change to shorter buffer
        UserEvent(26.0, "set_params", {
            "prompt": "techno, energetic, punchy",
            "temperature": 1.2,
            "buffer_size": 2.0
        }),
        # Rapid changes - stress test looping
        UserEvent(34.0, "set_params", {"prompt": "jazz, smooth", "temperature": 1.0, "buffer_size": 4.0}),
        UserEvent(36.0, "set_params", {"prompt": "rock, aggressive", "temperature": 1.3, "buffer_size": 4.0}),
        UserEvent(38.0, "set_params", {"prompt": "ambient, peaceful", "temperature": 0.9, "buffer_size": 4.0}),
    ]

