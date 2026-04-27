"""Granular Hybrid Synthesis Strategy (Section VI-B).

Addresses both Problem 1 and Problem 2. Uses the generative model to create
short gestural fragments, then employs granular synthesis to arrange them
in real-time.
"""

import torch
import numpy as np
import time
from typing import List, Dict, Tuple, Optional

from .base import MusicGenBase, PerformanceMetrics
from .simulation import UserEvent, StrategySimulator


class GranularHybridSynthesis(MusicGenBase):
    """
    Section VI-B: Granular-Hybrid Synthesis
    Addresses: Both Problem 1 and Problem 2

    Use generative model to create short gestural fragments, then employ
    granular synthesis to arrange fragments in real-time.
    """

    SETUP_ACTIONS = {"build_library"}
    IMMEDIATE_ACTIONS = {"set_granular_params"}
    BUFFER_SWITCH_ACTIONS = {"trigger"}

    def __init__(self, model_name: str = "facebook/musicgen-small",
                 shared_model: Optional[Tuple] = None):
        super().__init__(model_name, shared_model=shared_model)
        self.grain_library = {}
        self._granular_params = {
            "density": 10.0,
            "width": 1.0,
            "pitch_range": (0.9, 1.1),
            "position": 0.0,
            "position_spread": 0.1,
        }

    def handle_instant_event(self, event, pre_generated, buffer_duration):
        if event.action == "set_granular_params":
            self._granular_params.update(event.payload)
            return self._render_granular_buffer(self._granular_params, buffer_duration)
        elif event.action == "trigger":
            grain_id = event.payload
            if grain_id in self.grain_library:
                grain_data = self.grain_library[grain_id]
                return grain_data.get("audio") if isinstance(grain_data, dict) else grain_data
        return None

    def handle_generation_event(self, event, pre_generated, buffer_duration, generation_time_override=None):
        if event.action == "build_library":
            prompts = event.payload.get("prompts", [])
            grains_per_prompt = event.payload.get("grains_per_prompt", 10)
            grain_duration = event.payload.get("grain_duration", 0.5)
            if generation_time_override is not None:
                mock_time = generation_time_override * len(prompts) * grains_per_prompt * 0.1
                time.sleep(mock_time)
            else:
                self.build_grain_library(prompts, grains_per_prompt, grain_duration)
            return None
        return super().handle_generation_event(event, pre_generated, buffer_duration, generation_time_override)

    def reset_simulation_state(self):
        self._granular_params = {
            "density": 10.0,
            "width": 1.0,
            "pitch_range": (0.9, 1.1),
            "position": 0.0,
            "position_spread": 0.1,
        }

    def _render_granular_buffer(self, params: Dict, buffer_duration: float) -> np.ndarray:
        """Render a buffer of granular synthesis with given parameters."""
        if not self.grain_library:
            return np.zeros(int(buffer_duration * self.sample_rate))

        density = params.get("density", 10.0)
        width = params.get("width", 1.0)
        pitch_range = params.get("pitch_range", (0.9, 1.1))
        position = params.get("position", 0.0)
        position_spread = params.get("position_spread", 0.1)

        output_samples = int(buffer_duration * self.sample_rate)
        output = np.zeros(output_samples)

        num_grains = int(buffer_duration * density)
        grain_ids = list(self.grain_library.keys())

        if not grain_ids:
            return output

        for _ in range(num_grains):
            target_pos = position + np.random.uniform(-position_spread, position_spread)
            target_pos = np.clip(target_pos, 0.0, 1.0)

            grain_idx = int(target_pos * (len(grain_ids) - 1))
            grain_idx = np.clip(grain_idx, 0, len(grain_ids) - 1)
            grain_id = grain_ids[grain_idx]

            grain_data = self.grain_library[grain_id]
            grain_audio = grain_data.get("audio") if isinstance(grain_data, dict) else grain_data
            if grain_audio is None:
                continue

            grain_audio = grain_audio.copy()

            if width != 1.0:
                from scipy import signal
                new_length = int(len(grain_audio) * width)
                if new_length > 0:
                    grain_audio = signal.resample(grain_audio, new_length)

            pitch_factor = np.random.uniform(*pitch_range)
            if pitch_factor != 1.0:
                from scipy import signal
                new_length = int(len(grain_audio) / pitch_factor)
                if new_length > 0:
                    grain_audio = signal.resample(grain_audio, new_length)

            max_pos = max(0, output_samples - len(grain_audio))
            start_sample = np.random.randint(0, max(1, max_pos + 1))
            end_sample = min(start_sample + len(grain_audio), output_samples)
            grain_len = end_sample - start_sample

            output[start_sample:end_sample] += grain_audio[:grain_len]

        max_val = np.max(np.abs(output))
        if max_val > 0:
            output = output / max_val * 0.95

        return output

    def build_grain_library(self,
                          base_prompts: List[str],
                          grains_per_prompt: int = 5,
                          grain_duration: float = 0.5) -> List[PerformanceMetrics]:
        """
        Build library of grain gestures

        Args:
            base_prompts: List of prompt variations
            grains_per_prompt: Number of grains to generate per prompt
            grain_duration: Duration of each grain in seconds

        Returns:
            List of metrics from library generation
        """
        print(f"\n{'='*60}")
        print(f"GRANULAR-HYBRID SYNTHESIS (Section VI-B)")
        print(f"Building grain library...")
        print(f"Grain duration: {grain_duration}s")
        print(f"{'='*60}\n")

        all_metrics = []
        grain_id = 0
        base_seed = 42

        for prompt in base_prompts:
            print(f"Generating grains for: '{prompt[:50]}...'")

            for i in range(grains_per_prompt):
                torch.manual_seed(base_seed + i)

                audio, metrics = self.generate_buffer(
                    prompt, grain_duration, guidance_scale=3.0 + np.random.uniform(-0.5, 0.5))

                # Apply grain envelope
                audio = self._apply_grain_envelope(audio)

                self.grain_library[grain_id] = {
                    "audio": audio,
                    "prompt": prompt,
                    "duration": grain_duration
                }

                grain_id += 1
                metrics.strategy = "granular-hybrid (library generation)"
                all_metrics.append(metrics)

            print(f"  Generated {grains_per_prompt} grains\n")

        print(f"Grain library built with {len(self.grain_library)} grains")
        return all_metrics

    def realtime_granular_synthesis(self,
                                   duration: float = 10.0,
                                   grain_density: float = 20.0,
                                   grain_pitch_range: Tuple[float, float] = (0.8, 1.2)) -> Tuple[np.ndarray, PerformanceMetrics]:
        """
        Perform real-time granular synthesis from library

        Args:
            duration: Duration of output in seconds
            grain_density: Grains per second
            grain_pitch_range: Range for pitch variation (as playback rate multiplier)

        Returns:
            Tuple of (synthesized_audio, metrics)
        """
        print(f"\nReal-time granular synthesis:")
        print(f"  Duration: {duration}s")
        print(f"  Grain density: {grain_density} grains/sec")

        start_time = time.time()

        output_samples = int(duration * self.sample_rate)
        output = np.zeros(output_samples)

        num_grains = int(duration * grain_density)

        for i in range(num_grains):
            # Random grain selection
            grain_id = np.random.randint(0, len(self.grain_library))
            grain_data = self.grain_library[grain_id]
            grain_audio = grain_data["audio"].copy()

            # Random pitch shift (via resampling)
            pitch_factor = np.random.uniform(*grain_pitch_range)
            grain_audio = self._pitch_shift(grain_audio, pitch_factor)

            # Random position
            position = np.random.uniform(0, duration - grain_data["duration"])
            start_sample = int(position * self.sample_rate)
            end_sample = min(start_sample + len(grain_audio), output_samples)

            # Add grain to output
            grain_len = end_sample - start_sample
            output[start_sample:end_sample] += grain_audio[:grain_len]

        # Normalize
        output = output / np.max(np.abs(output) + 1e-8)

        synthesis_time = time.time() - start_time

        metrics = PerformanceMetrics(
            generation_time=synthesis_time,
            audio_duration=duration,
            buffer_length=duration,
            real_time_ratio=duration / synthesis_time,
            control_latency=1.0 / grain_density,  # Grain-level control!
            strategy="granular-hybrid (real-time synthesis)"
        )

        print(f"Synthesis time: {synthesis_time:.3f}s")
        print(f"Grain-level control latency: {metrics.control_latency*1000:.1f}ms")

        return output, metrics

    def _apply_grain_envelope(self, audio: np.ndarray) -> np.ndarray:
        """Apply windowing envelope to grain"""
        # Gaussian window
        window = np.hanning(len(audio))
        return audio * window

    def _pitch_shift(self, audio: np.ndarray, factor: float) -> np.ndarray:
        """Simple pitch shift via resampling"""
        from scipy import signal
        new_length = int(len(audio) / factor)
        return signal.resample(audio, new_length)


def create_granular_timeline() -> List[UserEvent]:
    """
    Timeline for Granular Hybrid Synthesis Strategy.
    Grain library from prompts with traditional granular controls.
    Position parameter moves through prompt space.
    """
    return [
        # Build initial grain library
        UserEvent(0.0, "build_library", {
            "prompts": ["ambient pad, soft, warm", "percussive hit, sharp", "textural noise, grainy"],
            "grains_per_prompt": 10,
            "grain_duration": 0.5
        }),
        # Start granular playback
        UserEvent(0.0, "set_granular_params", {
            "density": 10.0,
            "width": 1.0,
            "pitch_range": (0.9, 1.1),
            "position": 0.0,
            "position_spread": 0.1
        }),
        # Increase density
        UserEvent(4.0, "set_granular_params", {
            "density": 20.0,
            "width": 1.0,
            "pitch_range": (0.9, 1.1),
            "position": 0.0,
            "position_spread": 0.1
        }),
        # Move toward percussive, shorter grains
        UserEvent(8.0, "set_granular_params", {
            "density": 25.0,
            "width": 0.4,
            "pitch_range": (0.8, 1.2),
            "position": 0.5,
            "position_spread": 0.2
        }),
        # Full percussive, wide pitch
        UserEvent(12.0, "set_granular_params", {
            "density": 30.0,
            "width": 0.3,
            "pitch_range": (0.5, 2.0),
            "position": 1.0,
            "position_spread": 0.1
        }),
        # Move to textural noise
        UserEvent(16.0, "set_granular_params", {
            "density": 15.0,
            "width": 0.8,
            "pitch_range": (0.7, 1.3),
            "position": 2.0,
            "position_spread": 0.3
        }),
        # Sweep back through all prompts
        UserEvent(20.0, "set_granular_params", {
            "density": 20.0,
            "width": 0.6,
            "pitch_range": (0.9, 1.1),
            "position": 1.0,
            "position_spread": 0.8
        }),
        # Rapid density modulation
        UserEvent(24.0, "set_granular_params", {"density": 5.0, "width": 0.5, "pitch_range": (1.0, 1.0), "position": 0.5, "position_spread": 0.3}),
        UserEvent(24.2, "set_granular_params", {"density": 35.0, "width": 0.5, "pitch_range": (1.0, 1.0), "position": 0.5, "position_spread": 0.3}),
        UserEvent(24.4, "set_granular_params", {"density": 5.0, "width": 0.5, "pitch_range": (1.0, 1.0), "position": 0.5, "position_spread": 0.3}),
        UserEvent(24.6, "set_granular_params", {"density": 35.0, "width": 0.5, "pitch_range": (1.0, 1.0), "position": 0.5, "position_spread": 0.3}),
        # Regenerate library mid-performance
        UserEvent(28.0, "build_library", {
            "prompts": ["orchestral strings, lush", "brass stab, bold"],
            "grains_per_prompt": 10,
            "grain_duration": 0.5
        }),
        # # Continue with new library
        # UserEvent(28.0, "set_granular_params", {
        #     "density": 12.0,
        #     "width": 1.2,
        #     "pitch_range": (0.95, 1.05),
        #     "position": 0.0,
        #     "position_spread": 0.2
        # }),
    ]

