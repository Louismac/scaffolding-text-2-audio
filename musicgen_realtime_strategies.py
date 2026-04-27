"""
Real-Time Audio Generation for Live Performance: MusicGen Implementation
Demonstrates buffer-quantised input and non-real-time generation issues
and implements mitigation strategies from the paper.

Requirements:
    pip install transformers torch scipy numpy --break-system-packages

Usage:
    python musicgen_realtime_strategies.py --strategy prebuffer --duration 10
"""

import numpy as np
import argparse
from typing import List, Optional
from pathlib import Path

from strategies import (
    # base
    load_musicgen_model, MusicGenBase,
    # simulation
    UserEvent, SimulationResults, RealtimePerformanceSimulator,
    save_all_results, load_all_results,
    # strategies
    LoopBasedStrategy, create_loop_timeline,
    TrajectoryPreGeneration, create_trajectory_timeline,
    OverlappingStreamingStrategy, create_overlap_timeline,
    CrossfadingStrategy, create_crossfade_timeline,
    ParameterSpaceInterpolation, create_param_space_timeline,
    GranularHybridSynthesis, create_granular_timeline,
    MelodyRNNStrategy, create_melody_rnn_timeline,
    # baseline / legacy
    demonstrate_baseline_issues, create_baseline_timeline,
)


# ============================================================================
# STRATEGY DISPATCH AND COMPARISON
# ============================================================================

def run_strategy_simulation(
    strategy_type: str,
    strategy: MusicGenBase,
    timeline: Optional[List[UserEvent]] = None,
    duration: Optional[float] = None,
    generation_time_override: Optional[float] = None,
    verbose: bool = True
) -> SimulationResults:
    """
    Run a simulation for a specific strategy type with appropriate timeline.

    Args:
        strategy_type: One of "loop", "trajectory", "overlap", "crossfade", "param_space", "granular", "baseline"
        strategy: The strategy instance
        timeline: Custom timeline or None to use default for strategy type
        duration: Simulation duration or None to infer from timeline
        generation_time_override: Mock generation time for fast testing
        verbose: Print progress

    Returns:
        SimulationResults
    """
    # Select appropriate timeline
    timeline_funcs = {
        "loop": create_loop_timeline,
        "trajectory": create_trajectory_timeline,
        "overlap": create_overlap_timeline,
        "crossfade": create_crossfade_timeline,
        "param_space": create_param_space_timeline,
        "granular": create_granular_timeline,
        "baseline": create_baseline_timeline,
        "note_loop":create_melody_rnn_timeline
    }

    if timeline is None:
        if strategy_type not in timeline_funcs:
            raise ValueError(f"Unknown strategy type: {strategy_type}")
        timeline = timeline_funcs[strategy_type]()

    if duration is None:
        duration = max(e.time for e in timeline) + 10.0


    if verbose:
        print(f"\n{'='*60}")
        print(f"STRATEGY SIMULATION: {strategy_type.upper()}")
        print(f"Timeline events: {len(timeline)}")
        print(f"Duration: {duration:.1f}s")
        print(f"Playback: loops current buffer when waiting (no silence)")
        print(f"{'='*60}\n")

    # Create simulator - looping=True by default (silence never acceptable)
    sim = RealtimePerformanceSimulator(strategy)

    results = sim.run_simulation(
        timeline, duration,
        generation_time_override=generation_time_override,
        verbose=verbose
    )

    return results


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MusicGen Real-Time Performance Strategies"
    )
    parser.add_argument(
        "--strategy",
        choices=["all", "overlap", "loop", "trajectory",
                "streaming", "crossfade", "param-interp", "granular", "note_loop"],
        default="all",
        help="Which strategy to run"
    )
    parser.add_argument(
        "--sim-style",
        choices=["responsive", "sparse", "burst", "adaptive"],
        default="responsive",
        help="Performance style for simulation (only used with --strategy simulate)"
    )
    parser.add_argument(
        "--sim-fast",
        action="store_true",
        help="Use mock generation times for fast simulation (no GPU needed)"
    )
    parser.add_argument(
        "--sim-gen-time",
        type=float,
        default=3.0,
        help="Mock generation time in seconds (only used with --sim-fast)"
    )
    parser.add_argument(
        "--model",
        default="facebook/musicgen-small",
        help="Model to use (small/medium/large)"
    )
    parser.add_argument(
        "--save-results",
        type=str,
        default=None,
        help="Path to save simulation results (JSON format)"
    )
    parser.add_argument(
        "--load-results",
        type=str,
        default=None,
        help="Path to load previous results for plotting/analysis (skips simulation)"
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip audio export (useful with --sim-fast since audio would be silence)"
    )

    args = parser.parse_args()

    output_dir = Path(__file__).parent / "output"

    # Handle loading previous results for analysis/plotting
    if args.load_results:
        from strategies.simulation import plot_simulation_results

        print(f"Loading results from {args.load_results}")
        all_results = load_all_results(args.load_results)

        # Print comparison table
        print("\n" + "="*100)
        print("CROSS-STRATEGY COMPARISON (loaded from file)")
        print("="*100)
        print(f"{'Strategy':<15} {'Startup':>10} {'Avg Latency':>12} {'Best':>8} {'Worst':>8} {'Fresh':>8} {'Latency':>10}")
        print(f"{'':15} {'(setup)':>10} {'(response)':>12} {'':>8} {'':>8} {'%':>8} {'Loop %':>10}")
        print("-"*100)

        for name, result in all_results.items():
            startup = f"{result.startup_time:.1f}s" if result.startup_time > 0 else "0s"
            print(f"{name:<15} {startup:>10} {result.avg_input_to_playback:>10.2f}s "
                  f"{result.min_input_to_playback:>6.2f}s {result.max_input_to_playback:>6.2f}s "
                  f"{result.fresh_audio_percentage:>7.1f}% {result.latency_loop_percentage:>9.1f}%")

        # Plot results using standalone function
        for strategy_type, result in all_results.items():
            plot_simulation_results(
                result,
                save_path=output_dir / f"simulation_{strategy_type}.png"
            )

        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)
        exit(0)

    shared_model = None
    print(args.strategy,"note" in args.strategy)
    if not "note" in args.strategy:
        # Load model once for all strategies
        shared_model = load_musicgen_model(args.model)
         # Define all strategies with their matching timeline type keys
        strategy_configs = {
            "loop": LoopBasedStrategy(shared_model=shared_model),
            "trajectory": TrajectoryPreGeneration(shared_model=shared_model),
            "overlap": OverlappingStreamingStrategy(shared_model=shared_model),
            "crossfade": CrossfadingStrategy(shared_model=shared_model),
            "param_space": ParameterSpaceInterpolation(shared_model=shared_model),
            "granular": GranularHybridSynthesis(shared_model=shared_model),
        }
    else:
        strategy_configs = {"note_loop":MelodyRNNStrategy()}

    # Run real-time performance simulation with individual timelines per strategy
    gen_time_override = args.sim_gen_time if args.sim_fast else None

    if args.sim_fast:
        print(f"Fast simulation mode: using {args.sim_gen_time}s mock generation time")
    
    if not args.strategy == "all":
        strategy_configs = {x:y for x,y in strategy_configs.items() if x == args.strategy}

    all_results = {}

    print("\n" + "="*70)
    print("INDIVIDUAL STRATEGY SIMULATIONS WITH DEDICATED TIMELINES")
    print("="*70)

    # Run each strategy with its individual timeline
    for strategy_type, strategy in strategy_configs.items():
        results = run_strategy_simulation(
            strategy_type=strategy_type,
            strategy=strategy,
            generation_time_override=gen_time_override,
            verbose=True
        )
        all_results[strategy_type] = results
        print(results.summary())

    # Comparison table across all strategies
    print("\n" + "="*100)
    print("CROSS-STRATEGY COMPARISON")
    print("="*100)
    print(f"{'Strategy':<15} {'Startup':>10} {'Avg Latency':>12} {'Best':>8} {'Worst':>8} {'Fresh':>8} {'Latency':>10}")
    print(f"{'':15} {'(setup)':>10} {'(response)':>12} {'':>8} {'':>8} {'%':>8} {'Loop %':>10}")
    print("-"*100)

    for name, result in all_results.items():
        startup = f"{result.startup_time:.1f}s" if result.startup_time > 0 else "0s"
        print(f"{name:<15} {startup:>10} {result.avg_input_to_playback:>10.2f}s "
                f"{result.min_input_to_playback:>6.2f}s {result.max_input_to_playback:>6.2f}s "
                f"{result.fresh_audio_percentage:>7.1f}% {result.latency_loop_percentage:>9.1f}%")

    # Save results if requested
    if args.save_results:
        save_all_results(all_results, args.save_results)
    else:
        # Default save location
        default_path = output_dir / "simulation_results.json"
        save_all_results(all_results, str(default_path))

    # Plot results and export audio for each strategy
    for strategy_type, strategy in strategy_configs.items():
        sim = RealtimePerformanceSimulator(strategy)
        sim.plot_results(
            all_results[strategy_type],
            save_path=output_dir / f"simulation_{strategy_type}.png"
        )
        # Export audio bounce (skip if fast mode or --no-audio)
        if not args.sim_fast and not args.no_audio:
            all_results[strategy_type].export_audio(
                str(output_dir / f"simulation_{strategy_type}.wav"),
                sample_rate=strategy.sample_rate
            )

    print("\n" + "="*60)
    print("DEMONSTRATION COMPLETE")
    print("="*60)
    print("See comparison report above for performance analysis.")


if __name__ == "__main__":
    main()
