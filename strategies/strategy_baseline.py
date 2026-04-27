"""Baseline demonstration and generic timelines.

demonstrate_baseline_issues shows Problems 1 and 2 with unmitigated MusicGen.
create_baseline_timeline and create_sample_performance provide generic event
sequences used for baseline comparisons and legacy callers.
"""

from typing import List, Tuple, Optional
from pathlib import Path

from .base import MusicGenBase, PerformanceMetrics
from .simulation import UserEvent


def demonstrate_baseline_issues(model_name: str = "facebook/musicgen-small",
                                shared_model: Optional[Tuple] = None):
    """Demonstrate Problems 1 and 2 with baseline MusicGen"""
    print("\n" + "="*60)
    print("BASELINE DEMONSTRATION: Problems 1 and 2")
    print("="*60 + "\n")

    model = MusicGenBase(model_name=model_name, shared_model=shared_model)

    prompts = [
        "calm ambient electronic music",
        "energetic drum and bass",
        "mellow jazz piano"
    ]

    all_metrics = []
    output_dir = Path(__file__).parent.parent / "output"
    for i, prompt in enumerate(prompts):
        print(f"\nGenerating buffer {i+1}/3: '{prompt}'")
        audio, metrics = model.generate_buffer(prompt, duration=5.0)
        all_metrics.append(metrics)
        print(metrics)
        model.save_audio(audio, output_dir / f"baseline{i}.wav")

        # Demonstrate the issues
        if metrics.real_time_ratio < 1.0:
            print("\u26a0\ufe0f  PROBLEM 2 DETECTED: Non-real-time generation")
            print(f"   Cannot maintain continuous playback (Rg = {metrics.real_time_ratio:.3f} < 1.0)")

        if metrics.control_latency >= 2.0:
            print("\u26a0\ufe0f  PROBLEM 1 DETECTED: Buffer quantization")
            print(f"   High control latency ({metrics.control_latency:.1f}s >> 50ms threshold)")

    return all_metrics


def create_baseline_timeline() -> List[UserEvent]:
    """
    Timeline for Baseline (no mitigation).
    Simple prompt changes to establish baseline latency.
    """
    return [
        UserEvent(0.0, "prompt_change", "ambient electronic, calm"),
        UserEvent(8.0, "prompt_change", "ambient electronic, building"),
        UserEvent(16.0, "prompt_change", "ambient electronic, intense"),
        UserEvent(24.0, "prompt_change", "ambient electronic, resolving"),
        UserEvent(32.0, "prompt_change", "ambient electronic, peaceful"),
    ]


def create_sample_performance(style: str = "responsive") -> List[UserEvent]:
    """
    Create sample user event sequences for testing.

    For strategy-specific timelines, use:
    - create_loop_timeline()
    - create_trajectory_timeline()
    - create_overlap_timeline()
    - create_crossfade_timeline()
    - create_param_space_timeline()
    - create_granular_timeline()
    - create_baseline_timeline()
    """
    if style == "responsive":
        return [
            UserEvent(0.0, "prompt_change", "ambient electronic, calm, minimal"),
            UserEvent(4.0, "prompt_change", "ambient electronic, building tension"),
            UserEvent(8.0, "prompt_change", "ambient electronic, intense, driving"),
            UserEvent(12.0, "prompt_change", "ambient electronic, peak energy"),
            UserEvent(16.0, "prompt_change", "ambient electronic, resolving"),
            UserEvent(20.0, "prompt_change", "ambient electronic, peaceful"),
        ]
    elif style == "sparse":
        return [
            UserEvent(0.0, "prompt_change", "deep ambient drone, mysterious"),
            UserEvent(15.0, "prompt_change", "deep ambient drone, evolving"),
            UserEvent(30.0, "prompt_change", "deep ambient drone, fading"),
        ]
    elif style == "burst":
        return [
            UserEvent(0.0, "prompt_change", "techno beat, minimal"),
            UserEvent(10.0, "prompt_change", "techno beat, adding bass"),
            UserEvent(10.5, "prompt_change", "techno beat, adding synth"),
            UserEvent(11.0, "prompt_change", "techno beat, full energy"),
            UserEvent(11.5, "prompt_change", "techno beat, adding vocals"),
            UserEvent(20.0, "prompt_change", "techno beat, breakdown"),
        ]
    else:
        raise ValueError(f"Unknown style: {style}")
