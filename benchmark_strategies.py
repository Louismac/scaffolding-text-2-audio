"""
Benchmark each strategy N times and report mean, std, median, IQR, min, max.

Usage:
    python benchmark_strategies.py --n 5 --sim-gen-time 3.0
"""

import argparse
import numpy as np
from collections import defaultdict

from strategies import (
    load_musicgen_model,
    LoopBasedStrategy, TrajectoryPreGeneration, OverlappingStreamingStrategy,
    CrossfadingStrategy, ParameterSpaceInterpolation, GranularHybridSynthesis,
    MelodyRNNStrategy,
)
from musicgen_realtime_strategies import run_strategy_simulation

METRICS = [
    ("startup_time",            "Startup (s)"),
    ("avg_input_to_playback",   "Avg Latency (s)"),
    ("min_input_to_playback",   "Min Latency (s)"),
    ("max_input_to_playback",   "Max Latency (s)"),
    ("fresh_audio_percentage",  "Fresh Audio (%)"),
    ("latency_loop_percentage", "Latency Loop (%)"),
]


def benchmark(strategy_configs: dict, n: int, gen_time_override: float | None):
    stats: dict[str, dict[str, list]] = {s: defaultdict(list) for s in strategy_configs}

    for strategy_type, strategy in strategy_configs.items():
        print(f"\nBenchmarking '{strategy_type}' — {n} runs...")
        for i in range(n):
            print(f"  run {i+1}/{n}", end="\r", flush=True)
            result = run_strategy_simulation(
                strategy_type=strategy_type,
                strategy=strategy,
                generation_time_override=gen_time_override,
                verbose=False,
            )
            for attr, _ in METRICS:
                stats[strategy_type][attr].append(getattr(result, attr))
        print()

    return stats


STAT_COLS = [
    ("mean",   "mean"),
    ("std",    "std"),
    ("median", "median"),
    ("iqr",    "IQR"),
    ("min",    "min"),
    ("max",    "max"),
]

def _compute(vals: np.ndarray) -> dict:
    q25, q75 = np.percentile(vals, [25, 75])
    return {
        "mean":   np.mean(vals),
        "std":    np.std(vals),
        "median": np.median(vals),
        "iqr":    q75 - q25,
        "min":    np.min(vals),
        "max":    np.max(vals),
    }


def print_table(stats: dict, n: int):
    metric_w = 20
    col_w = 10
    total_w = metric_w + col_w * len(STAT_COLS)

    for strategy_type, metric_lists in stats.items():
        print(f"\n{'='*total_w}")
        print(f"  {strategy_type.upper()}  (n={n})")
        print(f"{'='*total_w}")
        header = f"{'Metric':<{metric_w}}" + "".join(f"{lbl:>{col_w}}" for _, lbl in STAT_COLS)
        print(header)
        print("-" * total_w)
        for attr, label in METRICS:
            vals = np.array(metric_lists[attr])
            s = _compute(vals)
            row = f"{label:<{metric_w}}"
            row += "".join(f"{s[k]:>{col_w}.2f}" for k, _ in STAT_COLS)
            print(row)

    print(f"\n{'='*total_w}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark MusicGen strategies")
    parser.add_argument("--n", type=int, default=5, help="Number of runs per strategy")
    parser.add_argument("--strategy", default="all",
                        choices=["all", "loop", "trajectory", "overlap",
                                 "crossfade", "param_space", "granular", "note_loop"])
    parser.add_argument("--sim-fast", action="store_true",
                        help="Use mock generation times (no GPU needed)")
    parser.add_argument("--sim-gen-time", type=float, default=3.0,
                        help="Mock generation time in seconds")
    parser.add_argument("--model", default="facebook/musicgen-small")
    args = parser.parse_args()

    gen_time_override = args.sim_gen_time if args.sim_fast else None

    note_only = args.strategy == "note_loop"
    all_strats = args.strategy == "all"

    if not note_only:
        shared_model = load_musicgen_model(args.model)
        musicgen_configs = {
            "loop":        LoopBasedStrategy(shared_model=shared_model),
            "trajectory":  TrajectoryPreGeneration(shared_model=shared_model),
            "overlap":     OverlappingStreamingStrategy(shared_model=shared_model),
            "crossfade":   CrossfadingStrategy(shared_model=shared_model),
            "param_space": ParameterSpaceInterpolation(shared_model=shared_model),
            "granular":    GranularHybridSynthesis(shared_model=shared_model),
        }
        if not all_strats:
            musicgen_configs = {k: v for k, v in musicgen_configs.items() if k == args.strategy}
    else:
        musicgen_configs = {}

    note_configs = {"note_loop": MelodyRNNStrategy()} if (all_strats or note_only) else {}

    strategy_configs = {**musicgen_configs, **note_configs}

    stats = benchmark(strategy_configs, args.n, gen_time_override)
    print_table(stats, args.n)


if __name__ == "__main__":
    main()
