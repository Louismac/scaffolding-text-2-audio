"""
MusicGen Duration Benchmark Experiment

Generates audio at different durations (0.1, 0.5, 1, 2, 5, 10 seconds)
across the 3 MusicGen model sizes (small, medium, large).

Usage:
    python musicgen_duration_benchmark.py
    python musicgen_duration_benchmark.py --output-dir ./results
    python musicgen_duration_benchmark.py --models small medium  # subset of models
"""

import torch
import time
import argparse
import json
import csv
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional
import numpy as np
import scipy.io.wavfile as wavfile
import warnings
warnings.filterwarnings('ignore')


@dataclass
class BenchmarkResult:
    model_name: str
    model_size: str
    duration_requested: float
    duration_actual: float
    generation_time: float
    real_time_ratio: float
    tokens_generated: int
    device: str

    def __repr__(self):
        return (f"{self.model_size:>6} | {self.duration_requested:>5.1f}s | "
                f"gen: {self.generation_time:>6.2f}s | "
                f"RTR: {self.real_time_ratio:>5.2f}x")


MODELS = {
    "small": "facebook/musicgen-small",
    "medium": "facebook/musicgen-medium",
    "large": "facebook/musicgen-large",
}

DURATIONS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

PROMPT = "ambient electronic music, calm and atmospheric"


def load_model(model_name: str):
    """Load MusicGen model and processor."""
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_name)
    model = MusicgenForConditionalGeneration.from_pretrained(model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model.to(device)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Loaded on {device} ({param_count:.0f}M parameters)")

    return model, processor, device


def generate_audio(model, processor, device, duration: float, prompt: str) -> BenchmarkResult:
    """Generate audio and measure performance."""
    sample_rate = model.config.audio_encoder.sampling_rate
    frame_rate = 50  # MusicGen uses 50 Hz token rate
    max_new_tokens = int(duration * frame_rate)

    inputs = processor(
        text=[prompt],
        padding=True,
        return_tensors="pt",
    ).to(device)

    # Warmup for very short generations
    if duration <= 0.5:
        torch.cuda.synchronize() if device.type == "cuda" else None

    start_time = time.time()

    with torch.no_grad():
        audio_values = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            guidance_scale=3.0,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    generation_time = time.time() - start_time

    audio_array = audio_values[0, 0].cpu().numpy()
    actual_duration = len(audio_array) / sample_rate

    return audio_array, BenchmarkResult(
        model_name=model.config._name_or_path,
        model_size=model.config._name_or_path.split("-")[-1],
        duration_requested=duration,
        duration_actual=actual_duration,
        generation_time=generation_time,
        real_time_ratio=actual_duration / generation_time if generation_time > 0 else float('inf'),
        tokens_generated=max_new_tokens,
        device=str(device),
    )


def run_benchmark(
    models_to_test: List[str],
    durations: List[float],
    prompt: str,
    output_dir: Path,
    save_audio: bool = True,
    runs_per_config: int = 1,
) -> List[BenchmarkResult]:
    """Run the full benchmark across models and durations."""

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    if save_audio:
        audio_dir.mkdir(exist_ok=True)

    results: List[BenchmarkResult] = []

    print("\n" + "=" * 70)
    print("MUSICGEN DURATION BENCHMARK")
    print("=" * 70)
    print(f"Models: {models_to_test}")
    print(f"Durations: {durations}")
    print(f"Runs per config: {runs_per_config}")
    print(f"Output: {output_dir}")
    print("=" * 70 + "\n")

    for model_size in models_to_test:
        model_name = MODELS[model_size]
        model, processor, device = load_model(model_name)
        sample_rate = model.config.audio_encoder.sampling_rate

        print(f"\n--- {model_size.upper()} ({model_name}) ---\n")

        for duration in durations:
            for run in range(runs_per_config):
                run_label = f" (run {run+1}/{runs_per_config})" if runs_per_config > 1 else ""
                print(f"Generating {duration}s{run_label}...", end=" ", flush=True)

                audio, result = generate_audio(model, processor, device, duration, prompt)
                results.append(result)

                print(result)

                if save_audio and run == 0:  # Only save first run
                    filename = audio_dir / f"{model_size}_{duration}s.wav"
                    wavfile.write(filename, sample_rate, audio)

        # Free memory before loading next model
        del model, processor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return results


def save_results(results: List[BenchmarkResult], output_dir: Path):
    """Save results to CSV and JSON."""

    # CSV
    csv_path = output_dir / "benchmark_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
    print(f"\nSaved CSV: {csv_path}")

    # JSON
    json_path = output_dir / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"Saved JSON: {json_path}")


def print_summary_table(results: List[BenchmarkResult]):
    """Print a summary table of results."""

    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)

    # Group by model size
    models = sorted(set(r.model_size for r in results))
    durations = sorted(set(r.duration_requested for r in results))

    # Header
    header = f"{'Duration':<10}"
    for model in models:
        header += f" | {model:^20}"
    print(header)
    print("-" * len(header))

    # Rows
    for dur in durations:
        row = f"{dur:<10.1f}"
        for model in models:
            matching = [r for r in results
                       if r.model_size == model and r.duration_requested == dur]
            if matching:
                avg_time = np.mean([r.generation_time for r in matching])
                avg_rtr = np.mean([r.real_time_ratio for r in matching])
                row += f" | {avg_time:>6.2f}s ({avg_rtr:>5.2f}x)"
            else:
                row += f" | {'N/A':^20}"
        print(row)

    print("\n(RTR = Real-Time Ratio, >1 means faster than real-time)")


def main():
    parser = argparse.ArgumentParser(description="MusicGen Duration Benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["small", "medium", "large"],
        default=["small", "medium", "large"],
        help="Models to benchmark",
    )
    parser.add_argument(
        "--durations",
        nargs="+",
        type=float,
        default=DURATIONS,
        help="Durations to test (in seconds)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "benchmark_output",
        help="Output directory for results",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of runs per configuration (for averaging)",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip saving audio files",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=PROMPT,
        help="Text prompt for generation",
    )

    args = parser.parse_args()

    results = run_benchmark(
        models_to_test=args.models,
        durations=args.durations,
        prompt=args.prompt,
        output_dir=args.output_dir,
        save_audio=not args.no_audio,
        runs_per_config=args.runs,
    )

    save_results(results, args.output_dir)
    print_summary_table(results)

    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
