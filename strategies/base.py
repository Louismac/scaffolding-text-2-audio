"""Shared base classes and model-loading utilities for MusicGen strategies."""

import torch
import scipy.io.wavfile as wavfile
import numpy as np
import time
from typing import Tuple, Optional, Any, Dict
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')


@dataclass
class PerformanceMetrics:
    """Track performance metrics for analysis"""
    generation_time: float
    audio_duration: float
    buffer_length: float
    real_time_ratio: float
    control_latency: float
    strategy: str

    def __repr__(self):
        return (f"\n{'='*60}\n"
                f"Strategy: {self.strategy}\n"
                f"Generation Time: {self.generation_time:.3f}s\n"
                f"Audio Duration: {self.audio_duration:.3f}s\n"
                f"Real-Time Ratio (Rg): {self.real_time_ratio:.3f}x\n"
                f"Buffer Length (B): {self.buffer_length:.3f}s\n"
                f"Control Latency (Lc): {self.control_latency:.3f}s\n"
                f"Problem 1 (Buffer Quantization): {'YES' if self.control_latency >= 2.0 else 'NO'}\n"
                f"Problem 2 (Non-Real-Time): {'YES' if self.real_time_ratio < 1.0 else 'NO'}\n"
                f"{'='*60}\n")


def load_musicgen_model(model_name: str = "facebook/musicgen-small"):
    """
    Load MusicGen model and processor once for sharing across strategies.

    Args:
        model_name: HuggingFace model identifier
                   - facebook/musicgen-small (300M, faster)
                   - facebook/musicgen-medium (1.5B)
                   - facebook/musicgen-large (3.3B, slower but higher quality)

    Returns:
        Tuple of (model, processor, device)
    """
    print(f"Loading model: {model_name}...")
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_name)
    model = MusicgenForConditionalGeneration.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"Model loaded on: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    return model, processor, device


def load_musicgen_melody_model(model_name: str = "facebook/musicgen-melody"):
    """
    Load MusicGen-Melody model for audio-conditioned generation.

    Args:
        model_name: HuggingFace model identifier
                   - facebook/musicgen-melody (1.5B, melody conditioning)
                   - facebook/musicgen-melody-large (3.3B, higher quality)

    Returns:
        Tuple of (model, processor, device)
    """
    print(f"Loading melody model: {model_name}...")
    from transformers import AutoProcessor, MusicgenMelodyForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_name)
    model = MusicgenMelodyForConditionalGeneration.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"Melody model loaded on: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    return model, processor, device


class MusicGenBase:
    """Base class for MusicGen with performance monitoring"""

    def __init__(self, model_name: str = "facebook/musicgen-small",
                 shared_model: Optional[Tuple] = None):
        """
        Initialize MusicGen model

        Args:
            model_name: HuggingFace model identifier (used only if shared_model is None)
            shared_model: Optional tuple of (model, processor, device) for sharing
        """
        if shared_model is not None:
            self.model, self.processor, self.device = shared_model
            print("Using shared model instance")
        else:
            self.model, self.processor, self.device = load_musicgen_model(model_name)

        self.sample_rate = self.model.config.audio_encoder.sampling_rate
        self.frame_rate = 50  # MusicGen uses 50 Hz token rate

    def generate_buffer(self,
                       prompt: str,
                       duration: float = 5.0,
                       guidance_scale: float = 3.0) -> Tuple[np.ndarray, PerformanceMetrics]:
        """
        Generate a single audio buffer and measure performance

        Args:
            prompt: Text description of music to generate
            duration: Duration in seconds
            guidance_scale: Classifier-free guidance scale

        Returns:
            Tuple of (audio_array, performance_metrics)
        """
        max_new_tokens = int(duration * self.frame_rate)

        inputs = self.processor(
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        start_time = time.time()

        with torch.no_grad():
            audio_values = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                guidance_scale=guidance_scale
            )

        generation_time = time.time() - start_time

        audio_array = audio_values[0, 0].cpu().numpy()
        actual_duration = len(audio_array) / self.sample_rate

        metrics = PerformanceMetrics(
            generation_time=generation_time,
            audio_duration=actual_duration,
            buffer_length=actual_duration,
            real_time_ratio=actual_duration / generation_time,
            control_latency=actual_duration,  # For single buffer
            strategy="baseline"
        )

        return audio_array, metrics

    def save_audio(self, audio: np.ndarray, filename: str):
        """Save audio to WAV file"""
        print(f"saving {len(audio)} {filename}")
        wavfile.write(filename, self.sample_rate, audio)
        print(f"Saved: {filename}")

    # === Simulation event handling protocol ===
    # Strategies override these to handle their specific events.
    # The RealtimePerformanceSimulator delegates to these methods.

    SETUP_ACTIONS: set = set()
    IMMEDIATE_ACTIONS: set = set()
    BUFFER_SWITCH_ACTIONS: set = set()

    def handle_instant_event(self, event, pre_generated: Dict[str, Any],
                             buffer_duration: float) -> Optional[np.ndarray]:
        """Handle instant events (IMMEDIATE_ACTIONS and BUFFER_SWITCH_ACTIONS).

        Returns audio array to play, or None for silence.
        """
        return None

    def handle_generation_event(self, event, pre_generated: Dict[str, Any],
                                buffer_duration: float,
                                generation_time_override: Optional[float] = None) -> Optional[np.ndarray]:
        """Handle events requiring generation (including SETUP_ACTIONS).

        Called inside the generation lock for async events, or synchronously
        during the setup phase. Returns audio or None.
        """
        if event.action == "prompt_change":
            if generation_time_override is not None:
                time.sleep(generation_time_override)
                return np.zeros(int(buffer_duration * self.sample_rate))
            audio, _ = self.generate_buffer(event.payload, buffer_duration)
            return audio
        if generation_time_override is not None:
            time.sleep(generation_time_override)
        return None

    def post_process_audio(self, audio: np.ndarray) -> np.ndarray:
        """Post-process generated audio (e.g. overlap center extraction)."""
        return audio

    def reset_simulation_state(self) -> None:
        """Reset strategy-specific simulation state between runs."""
        pass

    def get_playback_duration(self, buffer_duration: float) -> float:
        """Actual playback duration per generation (may differ from buffer_duration)."""
        return buffer_duration
