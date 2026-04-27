"""Crossfading Strategy (Section V-B).

Addresses Problem 1 (buffer quantization) partially by generating multiple
parallel streams with different parameters and crossfading between them on
parameter change.
"""

import numpy as np
import time
from typing import List, Dict, Tuple, Optional, Any

from .base import MusicGenBase, PerformanceMetrics
from .simulation import UserEvent, StrategySimulator


class CrossfadingStrategy(MusicGenBase):
    """
    Section V-B: Crossfading Between Parameter States
    Addresses: Problem 1 (Buffer quantization) - Partially
    Requires: Rg >= N_streams

    Generate multiple parallel streams with different parameters.
    Crossfade between streams on parameter change.
    """

    SETUP_ACTIONS = {"define_streams"}
    IMMEDIATE_ACTIONS = {"set_stream"}

    def handle_instant_event(self, event, pre_generated, buffer_duration):
        if event.action == "set_stream":
            stream_name = event.payload.get("stream") if isinstance(event.payload, dict) else event.payload
            if stream_name and stream_name in pre_generated:
                return pre_generated[stream_name]
        return None

    def handle_generation_event(self, event, pre_generated, buffer_duration, generation_time_override=None):
        if event.action == "define_streams":
            num_streams = len(event.payload)
            if generation_time_override is not None:
                time.sleep(generation_time_override * num_streams)
            else:
                for name, prompt in event.payload.items():
                    audio, _ = self.generate_buffer(prompt, buffer_duration)
                    pre_generated[name] = audio
            return None
        return super().handle_generation_event(event, pre_generated, buffer_duration, generation_time_override)

    def generate_with_crossfade(self,
                               prompts: List[str],
                               buffer_duration: float = 5.0,
                               crossfade_duration: float = 0.5) -> Tuple[np.ndarray, List[PerformanceMetrics]]:
        """
        Generate sequence with crossfading between parameter changes

        Args:
            prompts: List of prompts to transition between
            buffer_duration: Duration of each buffer
            crossfade_duration: Duration of crossfade transition

        Returns:
            Tuple of (final_audio, metrics_list)
        """
        print(f"\n{'='*60}")
        print(f"CROSSFADING STRATEGY (Section V-B)")
        print(f"Crossfade duration: {crossfade_duration}s")
        print(f"{'='*60}\n")

        all_audio = []
        all_metrics = []

        for i in range(len(prompts) - 1):
            current_prompt = prompts[i]
            next_prompt = prompts[i + 1]

            print(f"Transition {i+1}: '{current_prompt[:30]}...' -> '{next_prompt[:30]}...'")

            # Generate both streams
            print(f"  Generating current stream...")
            current_audio, current_metrics = self.generate_buffer(current_prompt, buffer_duration)
            print(f"  Generating next stream...")
            next_audio, next_metrics = self.generate_buffer(next_prompt, buffer_duration)

            # Crossfade between them
            crossfade_samples = int(crossfade_duration * self.sample_rate)
            crossfaded = self._spectral_crossfade(current_audio, next_audio, crossfade_samples)

            all_audio.append(crossfaded)

            # Update metrics (worst case: 2 concurrent streams)
            avg_metrics = PerformanceMetrics(
                generation_time=max(current_metrics.generation_time, next_metrics.generation_time),
                audio_duration=buffer_duration,
                buffer_length=buffer_duration,
                real_time_ratio=min(current_metrics.real_time_ratio, next_metrics.real_time_ratio) / 2,
                control_latency=buffer_duration + crossfade_duration,
                strategy="crossfading"
            )
            all_metrics.append(avg_metrics)

            print(f"  Effective Rg with 2 streams: {avg_metrics.real_time_ratio:.3f}x")

        final_audio = np.concatenate(all_audio)
        return final_audio, all_metrics

    def _spectral_crossfade(self, audio1: np.ndarray, audio2: np.ndarray,
                           fade_samples: int) -> np.ndarray:
        """Apply crossfade between two audio segments"""
        # Simple amplitude crossfade (could be improved with spectral morphing)
        min_len = min(len(audio1), len(audio2))

        fade_out = np.linspace(1, 0, fade_samples)
        fade_in = np.linspace(0, 1, fade_samples)

        result = audio1.copy()
        crossfade_start = len(audio1) - fade_samples

        result[crossfade_start:] *= fade_out
        result[crossfade_start:] += audio2[:fade_samples] * fade_in

        return result


def create_crossfade_timeline() -> List[UserEvent]:
    """
    Timeline for Crossfade Strategy.
    Pre-generate multiple streams, crossfade between them.
    """
    return [
        # Define streams to pre-generate
        UserEvent(0.0, "define_streams", {
            "A": "soft ambient pad, calm, ethereal",
            "B": "driving electronic, energetic, pulsing",
            "C": "dark atmospheric, ominous, tension",
            "D": "bright melodic, uplifting, hopeful"
        }),
        # Start with stream A
        UserEvent(0.0, "set_stream", {"stream": "A", "crossfade_time": 0.0}),
        # Crossfade to B
        UserEvent(8.0, "set_stream", {"stream": "B", "crossfade_time": 2.0}),
        # Quick crossfade to C
        UserEvent(14.0, "set_stream", {"stream": "C", "crossfade_time": 0.5}),
        # Slow crossfade to D
        UserEvent(20.0, "set_stream", {"stream": "D", "crossfade_time": 4.0}),
        # Interrupt crossfade - change target mid-fade
        UserEvent(28.0, "set_stream", {"stream": "A", "crossfade_time": 2.0}),
        UserEvent(29.0, "set_stream", {"stream": "B", "crossfade_time": 1.0}),
        # Return to calm
        UserEvent(34.0, "set_stream", {"stream": "A", "crossfade_time": 3.0}),
    ]


