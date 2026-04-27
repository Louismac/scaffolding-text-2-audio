"""Real-time performance simulation infrastructure.

Provides the event/segment dataclasses and the RealtimePerformanceSimulator
used to measure latency and responsiveness of each strategy.

This simulator uses actual threading and real-time sleep to accurately
measure latency, underruns, and responsiveness under realistic conditions.
"""

import numpy as np
import time
import threading
import queue
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from collections import deque

from .base import MusicGenBase


@dataclass
class UserEvent:
    """Represents a user action during simulated performance"""
    time: float                    # When user acted (simulation time in seconds)
    action: str                    # "prompt_change", "parameter_tweak", "trigger"
    payload: Any                   # New prompt, parameter values, grain id, etc.

    def __repr__(self):
        return f"UserEvent(t={self.time:.2f}s, {self.action}: {str(self.payload)[:30]}...)"

    def to_dict(self) -> Dict:
        return {"time": self.time, "action": self.action, "payload": self.payload}

    @classmethod
    def from_dict(cls, d: Dict) -> "UserEvent":
        return cls(time=d["time"], action=d["action"], payload=d["payload"])


@dataclass
class AudioSegment:
    """A generated audio segment with metadata"""
    audio: np.ndarray
    source_event: UserEvent        # Which user input produced this
    generation_started: float      # Simulation time when generation began
    generation_completed: float    # Simulation time when audio became available
    generation_duration: float     # Actual wall-clock time to generate
    playback_started: Optional[float] = None  # When this segment started playing

    @property
    def input_to_available_latency(self) -> float:
        """Time from user input to audio being ready"""
        return self.generation_completed - self.source_event.time

    @property
    def input_to_playback_latency(self) -> Optional[float]:
        """Time from user input to audio actually being heard"""
        if self.playback_started is None:
            return None
        return self.playback_started - self.source_event.time

    def to_dict(self) -> Dict:
        """Serialize segment metadata (excludes audio data)"""
        return {
            "source_event": self.source_event.to_dict(),
            "generation_started": self.generation_started,
            "generation_completed": self.generation_completed,
            "generation_duration": self.generation_duration,
            "playback_started": self.playback_started,
            "input_to_available_latency": self.input_to_available_latency,
            "input_to_playback_latency": self.input_to_playback_latency,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "AudioSegment":
        return cls(
            audio=np.array([]),  # Audio not serialized
            source_event=UserEvent.from_dict(d["source_event"]),
            generation_started=d["generation_started"],
            generation_completed=d["generation_completed"],
            generation_duration=d["generation_duration"],
            playback_started=d.get("playback_started"),
        )


@dataclass
class SimulationSnapshot:
    """State snapshot at a point in simulation time"""
    sim_time: float
    playback_position: float       # How much audio has been "played"
    current_segment_age: float     # Age of currently playing segment's source event
    buffer_fullness: float         # Seconds of audio buffered ahead
    is_underrun: bool              # True if no audio available to play
    is_looping: bool = False       # True if looping current buffer (any reason)
    is_looping_intentional: bool = False  # Looping because no new user input
    is_looping_latency: bool = False      # Looping because waiting for generation
    pending_generations: int = 0   # Number of generations in progress
    latest_user_event_time: float = 0.0  # Most recent user input time
    staleness: float = 0.0         # Difference between latest input and what's playing

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "SimulationSnapshot":
        return cls(**d)


@dataclass
class SimulationResults:
    """Complete results from a simulation run"""
    snapshots: List[SimulationSnapshot]
    completed_segments: List[AudioSegment]
    total_underrun_time: float
    total_duration: float
    user_events: List[UserEvent]
    total_loop_time: float = 0.0  # Time spent looping (any reason)
    total_intentional_loop_time: float = 0.0  # Looping because no new input
    total_latency_loop_time: float = 0.0  # Looping because waiting for generation
    startup_time: float = 0.0  # Time from start until first audio plays

    @property
    def total_events(self) -> int:
        return len(self.user_events)

    @property
    def avg_input_to_available(self) -> float:
        latencies = [s.input_to_available_latency for s in self.completed_segments]
        return np.mean(latencies) if latencies else 0.0

    @property
    def avg_input_to_playback(self) -> float:
        """Average time from user input to hearing the result"""
        latencies = [s.input_to_playback_latency for s in self.completed_segments
                     if s.input_to_playback_latency is not None]
        return np.mean(latencies) if latencies else 0.0

    @property
    def max_input_to_playback(self) -> float:
        """Worst-case latency from user input to hearing result"""
        latencies = [s.input_to_playback_latency for s in self.completed_segments
                     if s.input_to_playback_latency is not None]
        return max(latencies) if latencies else 0.0

    @property
    def min_input_to_playback(self) -> float:
        """Best-case latency (shows benefit of pre-generation)"""
        latencies = [s.input_to_playback_latency for s in self.completed_segments
                     if s.input_to_playback_latency is not None]
        return min(latencies) if latencies else 0.0

    @property
    def avg_staleness(self) -> float:
        return np.mean([s.staleness for s in self.snapshots])

    @property
    def underrun_percentage(self) -> float:
        return (self.total_underrun_time / self.total_duration) * 100

    @property
    def loop_percentage(self) -> float:
        return (self.total_loop_time / self.total_duration) * 100

    @property
    def intentional_loop_percentage(self) -> float:
        """Looping because user hasn't given new input (expected behavior)"""
        return (self.total_intentional_loop_time / self.total_duration) * 100

    @property
    def latency_loop_percentage(self) -> float:
        """Looping because waiting for generation (forced by computation)"""
        return (self.total_latency_loop_time / self.total_duration) * 100

    @property
    def wasted_generations(self) -> int:
        """Segments that were generated but never played"""
        return sum(1 for s in self.completed_segments if s.playback_started is None)

    @property
    def fresh_audio_percentage(self) -> float:
        """Percentage of time playing newly generated (non-looped) audio"""
        return 100.0 - self.loop_percentage - self.underrun_percentage

    def summary(self) -> str:
        startup_info = f"Startup: {self.startup_time:.2f}s" if self.startup_time > 0 else "Startup: instant"
        return f"""
Simulation Results Summary
==========================
Duration: {self.total_duration:.1f}s | Events: {len(self.user_events)} | Segments: {len(self.completed_segments)}
{startup_info} (time until first audio plays)

Input-to-Playback Latency (after startup):
  Average: {self.avg_input_to_playback:.2f}s
  Best:    {self.min_input_to_playback:.2f}s
  Worst:   {self.max_input_to_playback:.2f}s

Audio Playback:
  Fresh audio:      {self.fresh_audio_percentage:.1f}%
  Looping total:    {self.loop_percentage:.1f}%
    - Intentional:  {self.intentional_loop_percentage:.1f}% (no new user input)
    - Latency:      {self.latency_loop_percentage:.1f}% (waiting for generation)
"""

    def to_dict(self) -> Dict:
        """Serialize results to dictionary (suitable for JSON)"""
        return {
            "snapshots": [s.to_dict() for s in self.snapshots],
            "completed_segments": [s.to_dict() for s in self.completed_segments],
            "user_events": [e.to_dict() for e in self.user_events],
            "total_underrun_time": self.total_underrun_time,
            "total_duration": self.total_duration,
            "total_loop_time": self.total_loop_time,
            "total_intentional_loop_time": self.total_intentional_loop_time,
            "total_latency_loop_time": self.total_latency_loop_time,
            "startup_time": self.startup_time,
            # Include computed properties for convenience
            "metrics": {
                "avg_input_to_playback": self.avg_input_to_playback,
                "min_input_to_playback": self.min_input_to_playback,
                "max_input_to_playback": self.max_input_to_playback,
                "avg_staleness": self.avg_staleness,
                "underrun_percentage": self.underrun_percentage,
                "loop_percentage": self.loop_percentage,
                "intentional_loop_percentage": self.intentional_loop_percentage,
                "latency_loop_percentage": self.latency_loop_percentage,
                "fresh_audio_percentage": self.fresh_audio_percentage,
            },
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "SimulationResults":
        """Deserialize from dictionary"""
        return cls(
            snapshots=[SimulationSnapshot.from_dict(s) for s in d["snapshots"]],
            completed_segments=[AudioSegment.from_dict(s) for s in d["completed_segments"]],
            user_events=[UserEvent.from_dict(e) for e in d["user_events"]],
            total_underrun_time=d["total_underrun_time"],
            total_duration=d["total_duration"],
            total_loop_time=d.get("total_loop_time", 0.0),
            total_intentional_loop_time=d.get("total_intentional_loop_time", 0.0),
            total_latency_loop_time=d.get("total_latency_loop_time", 0.0),
            startup_time=d.get("startup_time", 0.0),
        )

    def save(self, path: str) -> None:
        """Save results to JSON file"""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Saved results to {filepath}")

    @classmethod
    def load(cls, path: str) -> "SimulationResults":
        """Load results from JSON file"""
        with open(path, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def export_audio(self, path: str, sample_rate: int = 32000) -> None:
        """
        Export concatenated audio from all completed segments to a WAV file.

        Args:
            path: Output file path (.wav)
            sample_rate: Sample rate for the audio (default 32000 for MusicGen)
        """
        import scipy.io.wavfile as wavfile

        # Collect audio from segments that were actually played
        played_segments = [s for s in self.completed_segments
                          if s.playback_started is not None and len(s.audio) > 0]

        if not played_segments:
            print("No audio segments to export (segments may have been loaded from JSON without audio)")
            return

        # Sort by playback start time
        played_segments.sort(key=lambda s: s.playback_started)

        # Concatenate audio
        audio_chunks = [s.audio for s in played_segments]
        combined_audio = np.concatenate(audio_chunks)

        # Normalize to prevent clipping
        max_val = np.max(np.abs(combined_audio))
        if max_val > 0:
            combined_audio = combined_audio / max_val * 0.95

        # Convert to int16 for WAV
        audio_int16 = (combined_audio * 32767).astype(np.int16)

        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(filepath), sample_rate, audio_int16)
        print(f"Exported {len(played_segments)} segments ({len(combined_audio)/sample_rate:.1f}s) to {filepath}")


def plot_simulation_results(results: "SimulationResults",
                            save_path: Optional[str] = None):
    """
    Standalone function to visualize simulation results as a Gantt-chart timeline.

    Shows four tracks:
    1. Audio Generation - when audio is being generated (orange bars)
    2. Fresh Audio - when newly generated audio plays for the first time (green bars)
    3. Looped Audio - when audio is being looped/repeated (yellow bars)
    4. User Events - trigger points and when audio becomes available (markers)

    Args:
        results: SimulationResults from run_simulation or loaded from file
        save_path: Optional path to save figure
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("matplotlib required for plotting: pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(16, 6))

    # Y-levels for each track (Gantt-style)
    Y_GENERATION = 3
    Y_FRESH = 2
    Y_LOOPED = 1
    Y_EVENTS = 0

    bar_height = 0.6

    # Time offset: shift everything by startup_time so t=0 is when setup began
    # This makes the timeline show the full picture including setup phase
    time_offset = results.startup_time

    # Identify setup events (those at t=0 that are setup actions)
    SETUP_ACTIONS = {"define_grid", "build_library", "define_streams", "build_tree"}
    def is_setup_segment(seg):
        return seg.source_event.time == 0.0 and seg.source_event.action in SETUP_ACTIONS

    # Calculate cumulative start times for setup segments (they run sequentially)
    setup_segments = [seg for seg in results.completed_segments if is_setup_segment(seg)]
    setup_cumulative_starts = {}
    cumulative_time = 0.0
    for seg in setup_segments:
        setup_cumulative_starts[id(seg)] = cumulative_time
        cumulative_time += seg.generation_duration

    # Track 1: Audio Generation bars
    for seg in results.completed_segments:
        # Setup segments run sequentially starting at t=0
        # Performance segments need to be offset by startup_time
        if is_setup_segment(seg):
            left_pos = setup_cumulative_starts.get(id(seg), 0.0)
        else:
            left_pos = seg.generation_started + time_offset
        ax.barh(
            y=Y_GENERATION,
            width=seg.generation_duration,
            left=left_pos,
            height=bar_height,
            color='#FF8C00',  # Dark orange
            alpha=0.8,
            edgecolor='#CC7000',
            linewidth=1
        )

    # Track 2 & 3: Fresh vs Looped audio playback
    # We need to analyze snapshots to find continuous regions of fresh vs looped playback
    if results.snapshots:
        # Find contiguous regions of fresh audio (not looping, not underrun)
        fresh_start = None
        for snap in results.snapshots:
            is_fresh = not snap.is_looping and not snap.is_underrun and snap.playback_position > 0
            if is_fresh and fresh_start is None:
                fresh_start = snap.sim_time
            elif not is_fresh and fresh_start is not None:
                # End of fresh region
                ax.barh(
                    y=Y_FRESH,
                    width=snap.sim_time - fresh_start,
                    left=fresh_start + time_offset,
                    height=bar_height,
                    color='#32CD32',  # Lime green
                    alpha=0.8,
                    edgecolor='#228B22',
                    linewidth=1
                )
                fresh_start = None
        # Handle final region
        if fresh_start is not None:
            ax.barh(
                y=Y_FRESH,
                width=results.total_duration - fresh_start,
                left=fresh_start + time_offset,
                height=bar_height,
                color='#32CD32',
                alpha=0.8,
                edgecolor='#228B22',
                linewidth=1
            )

        # Find contiguous regions of looped audio
        loop_start = None
        loop_type = None  # 'intentional' or 'latency'
        for snap in results.snapshots:
            current_type = 'latency' if snap.is_looping_latency else ('intentional' if snap.is_looping_intentional else None)

            if snap.is_looping and loop_start is None:
                loop_start = snap.sim_time
                loop_type = current_type
            elif snap.is_looping and current_type != loop_type and loop_start is not None:
                # Loop type changed - end current region, start new one
                color = '#FFD700' if loop_type == 'intentional' else '#FFA500'  # Gold vs Orange
                edge = '#DAA520' if loop_type == 'intentional' else '#CC8400'
                ax.barh(
                    y=Y_LOOPED,
                    width=snap.sim_time - loop_start,
                    left=loop_start + time_offset,
                    height=bar_height,
                    color=color,
                    alpha=0.8,
                    edgecolor=edge,
                    linewidth=1
                )
                loop_start = snap.sim_time
                loop_type = current_type
            elif not snap.is_looping and loop_start is not None:
                # End of looped region
                color = '#FFD700' if loop_type == 'intentional' else '#FFA500'
                edge = '#DAA520' if loop_type == 'intentional' else '#CC8400'
                ax.barh(
                    y=Y_LOOPED,
                    width=snap.sim_time - loop_start,
                    left=loop_start + time_offset,
                    height=bar_height,
                    color=color,
                    alpha=0.8,
                    edgecolor=edge,
                    linewidth=1
                )
                loop_start = None
                loop_type = None
        # Handle final region
        if loop_start is not None:
            color = '#FFD700' if loop_type == 'intentional' else '#FFA500'
            edge = '#DAA520' if loop_type == 'intentional' else '#CC8400'
            ax.barh(
                y=Y_LOOPED,
                width=results.total_duration - loop_start,
                left=loop_start + time_offset,
                height=bar_height,
                color=color,
                alpha=0.8,
                edgecolor=edge,
                linewidth=1
            )

    # Track 4: User Events - markers for triggers and audio delivery
    def is_setup_event(event):
        return event.time == 0.0 and event.action in SETUP_ACTIONS

    # Map setup events to their corresponding segments for positioning
    setup_event_positions = {}
    for seg in setup_segments:
        start = setup_cumulative_starts.get(id(seg), 0.0)
        setup_event_positions[id(seg.source_event)] = start

    for event in results.user_events:
        # Setup events stay in setup timeline, performance events get offset
        if is_setup_event(event):
            # Find this event's position from corresponding segment
            event_x = 0.0  # Default to start
            for seg in setup_segments:
                if seg.source_event is event:
                    event_x = setup_cumulative_starts.get(id(seg), 0.0)
                    break
        else:
            event_x = event.time + time_offset
        # User input trigger (blue triangle pointing up)
        ax.scatter(
            [event_x], [Y_EVENTS + 0.15],
            marker='^', s=100, color='#4169E1', zorder=5,
            edgecolors='#1E3A8A', linewidths=1
        )

    # Audio ready markers (green diamond) - when generation completes
    for seg in results.completed_segments:
        if is_setup_segment(seg):
            # Ready time is cumulative start + duration
            ready_x = setup_cumulative_starts.get(id(seg), 0.0) + seg.generation_duration
        else:
            ready_x = seg.generation_completed + time_offset
        ax.scatter(
            [ready_x], [Y_EVENTS - 0.15],
            marker='D', s=80, color='#32CD32', zorder=5,
            edgecolors='#228B22', linewidths=1
        )

    # Draw connecting lines from user input to audio ready
    for seg in results.completed_segments:
        if is_setup_segment(seg):
            event_time = setup_cumulative_starts.get(id(seg), 0.0)
            ready_time = event_time + seg.generation_duration
        else:
            event_time = seg.source_event.time + time_offset
            ready_time = seg.generation_completed + time_offset
        ax.plot(
            [event_time, ready_time],
            [Y_EVENTS + 0.15, Y_EVENTS - 0.15],
            color='gray', linestyle=':', linewidth=1, alpha=0.5
        )

    # Styling
    ax.set_ylim(-0.5, 4)
    total_timeline = time_offset + results.total_duration
    ax.set_xlim(-0.5, total_timeline + 0.5)

    # Y-axis labels
    ax.set_yticks([Y_EVENTS, Y_LOOPED, Y_FRESH, Y_GENERATION])
    ax.set_yticklabels(['Events', 'Looped', 'Fresh', 'Generation'])

    ax.set_xlabel('Time (seconds)')
    ax.set_title('Real-Time Audio Generation Timeline', fontsize=14, fontweight='bold')

    # Add grid
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#FF8C00', edgecolor='#CC7000', label='Generating'),
        mpatches.Patch(facecolor='#32CD32', edgecolor='#228B22', label='Fresh Audio'),
        mpatches.Patch(facecolor='#FFD700', edgecolor='#DAA520', label='Loop (intentional)'),
        mpatches.Patch(facecolor='#FFA500', edgecolor='#CC8400', label='Loop (latency)'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='#4169E1',
                   markeredgecolor='#1E3A8A', markersize=10, label='User Input'),
        plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='#32CD32',
                   markeredgecolor='#228B22', markersize=8, label='Audio Ready'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', framealpha=0.9)

    # Add startup time annotation if applicable
    if results.startup_time > 0:
        # Vertical line at the end of setup phase (where performance begins)
        ax.axvline(x=time_offset, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax.annotate(
            f'Setup complete\nPerformance starts',
            xy=(time_offset, Y_GENERATION + 0.5),
            xytext=(time_offset + 1, Y_GENERATION + 0.7),
            fontsize=9,
            ha='left',
            arrowprops=dict(arrowstyle='->', color='red', alpha=0.7)
        )
        # Shade the setup region
        ax.axvspan(0, time_offset, alpha=0.1, color='gray', label='Setup phase')

    # Add metrics annotation
    startup_text = f"Setup: {results.startup_time:.1f}s\n" if results.startup_time > 0 else ""
    metrics_text = (
        f"{startup_text}"
        f"Avg latency: {results.avg_input_to_playback:.2f}s\n"
        f"Fresh: {results.fresh_audio_percentage:.1f}%  "
        f"Looped: {results.loop_percentage:.1f}%"
    )
    ax.text(
        0.02, 0.02, metrics_text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot to {save_path}")
    else:
        plt.show()

    return fig


def save_all_results(results: Dict[str, "SimulationResults"], path: str) -> None:
    """
    Save multiple strategy results to a single JSON file.

    Args:
        results: Dict mapping strategy names to SimulationResults
        path: Output file path
    """
    filepath = Path(path)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    data = {name: r.to_dict() for name, r in results.items()}
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(results)} strategy results to {filepath}")


def load_all_results(path: str) -> Dict[str, "SimulationResults"]:
    """
    Load multiple strategy results from a JSON file.

    Args:
        path: Input file path

    Returns:
        Dict mapping strategy names to SimulationResults
    """
    with open(path, "r") as f:
        data = json.load(f)
    return {name: SimulationResults.from_dict(r) for name, r in data.items()}


class RealtimePerformanceSimulator:
    """
    Real-time performance simulator using actual threading and wall-clock time.

    This simulator runs in actual real-time:
    - Playback thread consumes audio at the real sample rate
    - Generation happens asynchronously in background threads
    - Underruns occur when generation can't keep up with real time
    - All latency measurements are actual wall-clock measurements

    Note: Simulation duration = wall-clock duration (30s sim takes 30s real time)
    """

    def __init__(self,
                 strategy: MusicGenBase,
                 buffer_duration: float = 4.0,
                 crossfade_duration: float = 0.1,
                 looping: bool = True,
                 block_size: int = 512):
        """
        Args:
            strategy: The MusicGen strategy to test
            buffer_duration: Duration of each generated buffer (for generation requests)
            crossfade_duration: Crossfade time between segments
            looping: If True, loop current buffer when no new audio available.
                     Default True because silence is never acceptable in
                     real-time performance - always play something.
            block_size: Processing block size in samples (default 512, ~16ms at 32kHz).
                       This is how often parameters can affect output - like a real
                       audio engine's processing loop.
        """
        self.strategy = strategy
        self.buffer_duration = buffer_duration
        self.crossfade_duration = crossfade_duration
        self.sample_rate = strategy.sample_rate
        self.looping = looping
        self.block_size = block_size
        self.block_duration = block_size / strategy.sample_rate  # ~16ms at 32kHz

        self._pre_generated: Dict[str, Any] = {}

        # Thread-safe communication
        self._segment_queue: queue.Queue = queue.Queue()
        self._priority_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._generation_lock = threading.Lock()
        self._pending_count = 0
        self._pending_lock = threading.Lock()
        # Track when user events are triggered (not just when generation completes)
        self._latest_user_event_time = 0.0  # Any user input (for staleness)
        self._latest_audio_request_time = 0.0  # Events requiring new audio (for latency detection)
        self._user_event_lock = threading.Lock()

        # Shared state for crossfade: current audio being played
        self._current_playing_audio: Optional[np.ndarray] = None
        self._current_playing_position: int = 0  # Position in samples
        self._current_audio_lock = threading.Lock()

    def _apply_crossfade(self, outgoing: np.ndarray, incoming: np.ndarray,
                          outgoing_position: int) -> np.ndarray:
        """
        Apply crossfade from outgoing audio to incoming audio.

        Args:
            outgoing: The currently playing audio buffer
            incoming: The new audio buffer to switch to
            outgoing_position: Current playback position in outgoing (samples)

        Returns:
            New audio buffer with crossfade applied at the beginning
        """
        crossfade_samples = int(self.crossfade_duration * self.sample_rate)

        # Get remaining audio from outgoing buffer
        remaining_outgoing = outgoing[outgoing_position:]

        if len(remaining_outgoing) < crossfade_samples:
            # Not enough remaining - use what we have
            crossfade_samples = len(remaining_outgoing)

        if crossfade_samples == 0 or len(incoming) < crossfade_samples:
            # Can't crossfade - just return incoming
            return incoming

        # Create crossfade envelope
        fade_out = np.linspace(1.0, 0.0, crossfade_samples)
        fade_in = np.linspace(0.0, 1.0, crossfade_samples)

        # Apply crossfade to the beginning of incoming audio
        result = incoming.copy()
        outgoing_tail = remaining_outgoing[:crossfade_samples]

        # Blend: outgoing fades out, incoming fades in
        result[:crossfade_samples] = (
            outgoing_tail * fade_out +
            result[:crossfade_samples] * fade_in
        )

        return result

    def _dispatch_event_async(self,
                               event: UserEvent,
                               start_time: float,
                               generation_time_override: Optional[float]) -> None:
        """
        Dispatch event to appropriate handler in a background thread.
        Delegates to strategy.handle_instant_event or strategy.handle_generation_event.
        """
        action = event.action
        gen_start_wall = time.time()
        print(event)
        # Track pending generation
        with self._pending_lock:
            self._pending_count += 1

        try:
            # === IMMEDIATE CROSSFADE ACTIONS ===
            if action in self.strategy.IMMEDIATE_ACTIONS:
                sim_time = gen_start_wall - start_time
                new_audio = self.strategy.handle_instant_event(
                    event, self._pre_generated, self.buffer_duration)

                if new_audio is None or not isinstance(new_audio, np.ndarray):
                    new_audio = np.zeros(int(self.buffer_duration * self.sample_rate))
                else:
                    new_audio = new_audio.copy()

                # Apply crossfade with current playing audio
                with self._current_audio_lock:
                    current_audio = self._current_playing_audio
                    current_position = self._current_playing_position

                if current_audio is not None and len(current_audio) > 0:
                    new_audio = self._apply_crossfade(current_audio, new_audio, current_position)

                gen_end_wall = time.time()
                segment = AudioSegment(
                    audio=new_audio,
                    source_event=event,
                    generation_started=sim_time,
                    generation_completed=gen_end_wall - start_time,
                    generation_duration=gen_end_wall - gen_start_wall,
                )
                self._priority_queue.put(segment)
                return

            # === BUFFER SWITCH ACTIONS ===
            if action in self.strategy.BUFFER_SWITCH_ACTIONS:
                sim_time = gen_start_wall - start_time
                instant_audio = self.strategy.handle_instant_event(
                    event, self._pre_generated, self.buffer_duration)

                if instant_audio is None or not isinstance(instant_audio, np.ndarray):
                    new_audio = np.zeros(int(self.buffer_duration * self.sample_rate))
                else:
                    new_audio = instant_audio.copy()

                gen_end_wall = time.time()
                segment = AudioSegment(
                    audio=new_audio,
                    source_event=event,
                    generation_started=sim_time,
                    generation_completed=gen_end_wall - start_time,
                    generation_duration=gen_end_wall - gen_start_wall,
                )
                self._segment_queue.put(segment)
                return

            # === GENERATION REQUIRED ===
            with self._generation_lock:
                gen_actual_start = time.time()
                generated_audio = self.strategy.handle_generation_event(
                    event, self._pre_generated, self.buffer_duration, generation_time_override)
                gen_duration = time.time() - gen_actual_start

            gen_end_wall = time.time()

            if generated_audio is not None:
                generated_audio = self.strategy.post_process_audio(generated_audio)
            else:
                generated_audio = np.zeros(int(self.buffer_duration * self.sample_rate))

            segment = AudioSegment(
                audio=generated_audio,
                source_event=event,
                generation_started=gen_start_wall - start_time,
                generation_completed=gen_end_wall - start_time,
                generation_duration=gen_duration,
            )
            self._segment_queue.put(segment)

        finally:
            with self._pending_lock:
                self._pending_count -= 1

    def _event_scheduler_thread(self,
                                 events: List[UserEvent],
                                 start_time: float,
                                 generation_time_override: Optional[float],
                                 verbose: bool) -> None:
        """
        Thread that schedules events at their designated times.
        Spawns generation threads for each event.
        """
        generation_threads: List[threading.Thread] = []

        for event in events:
            if self._stop_event.is_set():
                break

            # Wait until event time
            target_time = start_time + event.time
            wait_time = target_time - time.time()
            if wait_time > 0:
                # Use small sleep intervals to check stop event
                while wait_time > 0 and not self._stop_event.is_set():
                    time.sleep(min(0.1, wait_time))
                    wait_time = target_time - time.time()

            if self._stop_event.is_set():
                break

            elapsed = time.time() - start_time
            if verbose:
                print(f"[{elapsed:6.2f}s] USER: {event.action} - {str(event.payload)[:40]}")

            # Update latest user event time immediately when triggered
            with self._user_event_lock:
                if event.time > self._latest_user_event_time:
                    self._latest_user_event_time = event.time
                # Track audio requests for latency detection
                # Setup actions don't count as audio requests
                if event.action not in self.strategy.SETUP_ACTIONS:
                    if event.time > self._latest_audio_request_time:
                        self._latest_audio_request_time = event.time

            # Spawn generation thread
            t = threading.Thread(
                target=self._dispatch_event_async,
                args=(event, start_time, generation_time_override),
                daemon=True
            )
            t.start()
            generation_threads.append(t)

        # Wait for all generations to complete
        for t in generation_threads:
            t.join(timeout=60.0)

    def _playback_thread(self,
                          start_time: float,
                          duration: float,
                          time_step: float,
                          verbose: bool) -> Tuple[List[SimulationSnapshot], List[AudioSegment], float, float, float, float]:
        """
        Thread that simulates real-time audio playback.
        Consumes segments from the queue at real-time rate.
        Returns snapshots, completed segments, and total underrun time.
        """
        playback_queue: deque = deque()
        current_segment: Optional[AudioSegment] = None
        current_segment_position = 0.0
        playback_position = 0.0

        snapshots: List[SimulationSnapshot] = []
        completed_segments: List[AudioSegment] = []
        total_underrun_time = 0.0
        total_loop_time = 0.0  # Track time spent looping (any reason)
        total_intentional_loop_time = 0.0  # Looping because no new input
        total_latency_loop_time = 0.0  # Looping because waiting for generation

        last_step_time = start_time
        last_underrun_print = -1.0
        last_loop_print = -1.0
        loop_count = 0

        # Persistent looping state (True while playing looped content)
        currently_looping = False
        current_loop_type: Optional[str] = None  # 'intentional' or 'latency'

        while not self._stop_event.is_set():
            current_time = time.time()
            sim_time = current_time - start_time

            if sim_time >= duration:
                break

            # === PRIORITY QUEUE: Immediate crossfade segments ===
            # The crossfade is already baked into the audio, so we just switch immediately
            priority_segment = None
            while True:
                try:
                    priority_segment = self._priority_queue.get_nowait()
                except queue.Empty:
                    break

            if priority_segment is not None:
                # Immediately switch to the priority segment
                priority_segment.playback_started = sim_time
                current_segment = priority_segment
                current_segment_position = 0.0
                loop_count = 0
                currently_looping = False  # Fresh segment
                current_loop_type = None
                completed_segments.append(priority_segment)

                # Update shared state for crossfade
                with self._current_audio_lock:
                    self._current_playing_audio = current_segment.audio.copy() if current_segment.audio is not None else None
                    self._current_playing_position = 0

                if verbose:
                    latency = priority_segment.input_to_available_latency
                    print(f"[{sim_time:6.2f}s] CROSSFADE: Immediate switch for "
                          f"{priority_segment.source_event.action} (latency: {latency*1000:.1f}ms)")

            # === REGULAR QUEUE: Segments that wait for current to finish ===
            while True:
                try:
                    segment = self._segment_queue.get_nowait()
                    playback_queue.append(segment)
                    completed_segments.append(segment)

                    if verbose:
                        latency = segment.input_to_available_latency
                        print(f"[{sim_time:6.2f}s] READY: Audio for event at "
                              f"t={segment.source_event.time:.2f}s (latency: {latency:.2f}s)")

                except queue.Empty:
                    break

            # Fresh audio tracking: segments from priority queue are always fresh
            # Regular queue segments become fresh when they start playing

            # Get latest event times from shared state (updated when events trigger)
            with self._user_event_lock:
                latest_user_event_time = self._latest_user_event_time
                latest_audio_request_time = self._latest_audio_request_time

            # Advance playback by real elapsed time
            real_elapsed = current_time - last_step_time
            last_step_time = current_time

            is_underrun = False

            # Get next segment if needed
            if current_segment is None and playback_queue:
                current_segment = playback_queue.popleft()
                current_segment.playback_started = sim_time
                current_segment_position = 0.0
                loop_count = 0
                currently_looping = False  # Fresh segment, not looping
                current_loop_type = None

                # Update shared state for crossfade (dispatch thread uses this)
                with self._current_audio_lock:
                    self._current_playing_audio = current_segment.audio.copy() if current_segment.audio is not None else None
                    self._current_playing_position = 0

                if verbose:
                    print(f"[{sim_time:6.2f}s] PLAY: Starting segment from "
                          f"event at t={current_segment.source_event.time:.2f}s")

            if current_segment is not None:
                current_segment_position += real_elapsed
                playback_position += real_elapsed

                # Update shared position for crossfade (samples)
                with self._current_audio_lock:
                    self._current_playing_position = int(current_segment_position * self.sample_rate)

                # Check if segment exhausted
                # Use actual audio length (handles overlap center extraction)
                segment_duration = len(current_segment.audio) / self.sample_rate if current_segment.audio is not None else self.buffer_duration
                if current_segment_position >= segment_duration:
                    if playback_queue:
                        # New segment available - switch to it
                        current_segment = playback_queue.popleft()
                        current_segment.playback_started = sim_time
                        current_segment_position = 0.0
                        loop_count = 0
                        currently_looping = False  # Fresh segment, not looping
                        current_loop_type = None

                        # Update shared state for crossfade
                        with self._current_audio_lock:
                            self._current_playing_audio = current_segment.audio.copy() if current_segment.audio is not None else None
                            self._current_playing_position = 0

                        if verbose:
                            print(f"[{sim_time:6.2f}s] PLAY: Starting segment from "
                                  f"event at t={current_segment.source_event.time:.2f}s")
                    elif self.looping:
                        # Loop mode: restart current segment
                        current_segment_position = 0.0

                        # Update shared position for crossfade
                        with self._current_audio_lock:
                            self._current_playing_position = 0

                        # We're looping the current buffer
                        loop_count += 1
                        currently_looping = True
                        total_loop_time += segment_duration

                        # Determine WHY we're looping:
                        # - If latest audio request is newer than what's playing -> latency loop
                        # - If we're playing the latest audio request -> intentional loop
                        if current_segment is not None and latest_audio_request_time > current_segment.source_event.time:
                            current_loop_type = 'latency'
                            total_latency_loop_time += segment_duration
                            loop_reason = "waiting for generation"
                        else:
                            current_loop_type = 'intentional'
                            total_intentional_loop_time += segment_duration
                            loop_reason = "no new user input"

                        if verbose and sim_time - last_loop_print >= 2.0:
                            print(f"[{sim_time:6.2f}s] LOOP: Repeating current buffer "
                                  f"(loop #{loop_count}, {loop_reason})")
                            last_loop_print = sim_time
                    else:
                        # No looping: underrun
                        current_segment = None
                        current_segment_position = 0.0
                        currently_looping = False
                        current_loop_type = None
            else:
                is_underrun = True
                total_underrun_time += real_elapsed

                # Print underrun warning every 0.5s
                if verbose and sim_time - last_underrun_print >= 0.5:
                    print(f"[{sim_time:6.2f}s] !! UNDERRUN - no audio available")
                    last_underrun_print = sim_time

            # Set snapshot flags from persistent state
            is_looping = currently_looping
            is_looping_intentional = currently_looping and current_loop_type == 'intentional'
            is_looping_latency = currently_looping and current_loop_type == 'latency'

            # Calculate staleness
            if current_segment is not None:
                current_segment_age = sim_time - current_segment.source_event.time
                staleness = latest_user_event_time - current_segment.source_event.time
            else:
                current_segment_age = 0.0
                staleness = sim_time - latest_user_event_time if latest_user_event_time > 0 else 0.0

            # Calculate buffer fullness (use actual audio lengths for overlap support)
            buffer_fullness = sum(
                len(seg.audio) / self.sample_rate if seg.audio is not None else self.buffer_duration
                for seg in playback_queue
            )
            if current_segment is not None:
                buffer_fullness += segment_duration - current_segment_position

            # Get pending count
            with self._pending_lock:
                pending = self._pending_count

            # Record snapshot
            snapshot = SimulationSnapshot(
                sim_time=sim_time,
                playback_position=playback_position,
                current_segment_age=current_segment_age,
                buffer_fullness=buffer_fullness,
                is_underrun=is_underrun,
                is_looping=is_looping,
                is_looping_intentional=is_looping_intentional,
                is_looping_latency=is_looping_latency,
                pending_generations=pending,
                latest_user_event_time=latest_user_event_time,
                staleness=max(0, staleness),
            )
            snapshots.append(snapshot)

            # Sleep for time_step (real-time pacing)
            time.sleep(time_step)

        return (snapshots, completed_segments, total_underrun_time, total_loop_time,
                total_intentional_loop_time, total_latency_loop_time)

    def _is_setup_event(self, event: UserEvent) -> bool:
        """Check if event is a setup action that must complete before performance."""
        return event.action in self.strategy.SETUP_ACTIONS

    def _run_setup_phase(self,
                          events: List[UserEvent],
                          generation_time_override: Optional[float],
                          verbose: bool) -> Tuple[List[UserEvent], float, List[AudioSegment]]:
        """
        Process setup events synchronously before real-time simulation starts.

        Returns:
            Tuple of (remaining_events, startup_time, setup_segments)
        """
        setup_events = [e for e in events if e.time == 0.0 and self._is_setup_event(e)]
        remaining_events = [e for e in events if e not in setup_events]

        if not setup_events:
            return remaining_events, 0.0, []

        if verbose:
            print(f"SETUP PHASE: {len(setup_events)} setup events to process")
            print("-" * 40)

        setup_start = time.time()
        setup_segments: List[AudioSegment] = []

        for event in setup_events:
            if verbose:
                print(f"  Setup: {event.action} - {str(event.payload)[:50]}...")

            # Process synchronously (blocking)
            gen_start = time.time()
            self._dispatch_event_sync(event, generation_time_override)
            gen_duration = time.time() - gen_start

            # Create segment for tracking
            segment = AudioSegment(
                audio=np.zeros(int(self.buffer_duration * self.sample_rate)),
                source_event=event,
                generation_started=0.0,
                generation_completed=gen_duration,
                generation_duration=gen_duration,
            )
            setup_segments.append(segment)

            if verbose:
                print(f"    Completed in {gen_duration:.2f}s")

        startup_time = time.time() - setup_start

        if verbose:
            print("-" * 40)
            print(f"SETUP COMPLETE: {startup_time:.2f}s total startup time")
            print(f"Performance can now begin.\n")

        return remaining_events, startup_time, setup_segments

    def _dispatch_event_sync(self, event: UserEvent, generation_time_override: Optional[float]) -> None:
        """Synchronously dispatch a setup event (blocking). Delegates to strategy."""
        self.strategy.handle_generation_event(
            event, self._pre_generated, self.buffer_duration, generation_time_override)

    def run_simulation(self,
                       user_events: List[UserEvent],
                       duration: float,
                       time_step: float = 0.05,
                       generation_time_override: Optional[float] = None,
                       verbose: bool = True) -> SimulationResults:
        """
        Run a complete real-time simulation of a performance.

        IMPORTANT: This runs in actual wall-clock time. A 30s simulation
        takes 30s of real time to complete (plus setup time).

        Setup events (define_grid, build_library, etc.) at t=0 are processed
        synchronously before the real-time simulation begins.

        Args:
            user_events: List of scheduled user actions
            duration: Total simulation duration in seconds
            time_step: Snapshot resolution (default 50ms)
            generation_time_override: If set, sleep this duration instead of
                                     actual generation (useful for testing)
            verbose: Print progress updates

        Returns:
            SimulationResults with all metrics
        """
        # Reset state
        self._segment_queue = queue.Queue()
        self._priority_queue = queue.Queue()
        self._stop_event.clear()
        self._pre_generated.clear()
        with self._pending_lock:
            self._pending_count = 0
        with self._user_event_lock:
            self._latest_user_event_time = 0.0
            self._latest_audio_request_time = 0.0
        with self._current_audio_lock:
            self._current_playing_audio = None
            self._current_playing_position = 0
        self.strategy.reset_simulation_state()

        event_queue = sorted(user_events, key=lambda e: e.time)

        if verbose:
            print(f"\n{'='*60}")
            print(f"REAL-TIME PERFORMANCE SIMULATION (wall-clock)")
            print(f"Strategy: {self.strategy.__class__.__name__}")
            print(f"Duration: {duration}s (actual wall-clock time)")
            print(f"Buffer: {self.buffer_duration}s")
            playback_dur = self.strategy.get_playback_duration(self.buffer_duration)
            if playback_dur != self.buffer_duration:
                print(f"Playback: {playback_dur:.1f}s per generation (strategy post-processing)")
            print(f"User events: {len(user_events)}")
            if generation_time_override:
                print(f"Mock generation time: {generation_time_override}s")
            print(f"{'='*60}\n")

        # Phase 1: Setup (synchronous, blocking)
        remaining_events, startup_time, setup_segments = self._run_setup_phase(
            event_queue, generation_time_override, verbose
        )

        # Phase 2: Real-time performance simulation
        start_time = time.time()

        # Start event scheduler thread (only for remaining events)
        scheduler_thread = threading.Thread(
            target=self._event_scheduler_thread,
            args=(remaining_events, start_time, generation_time_override, verbose),
            daemon=True
        )
        scheduler_thread.start()

        # Run playback on main thread
        (snapshots, completed_segments, total_underrun_time, total_loop_time,
         total_intentional_loop_time, total_latency_loop_time) = self._playback_thread(
            start_time, duration, time_step, verbose
        )

        # Include setup segments in completed list
        all_segments = setup_segments + completed_segments

        # Signal completion and wait for scheduler
        self._stop_event.set()
        scheduler_thread.join(timeout=5.0)

        actual_duration = time.time() - start_time

        if verbose:
            total_wall = startup_time + actual_duration
            print(f"\n[{actual_duration:6.2f}s] Simulation complete")
            print(f"    Startup: {startup_time:.1f}s + Performance: {actual_duration:.1f}s = {total_wall:.1f}s total")

        results = SimulationResults(
            snapshots=snapshots,
            completed_segments=all_segments,
            total_underrun_time=total_underrun_time,
            total_duration=duration,
            user_events=user_events,
            total_loop_time=total_loop_time,
            total_intentional_loop_time=total_intentional_loop_time,
            total_latency_loop_time=total_latency_loop_time,
            startup_time=startup_time,
        )

        if verbose:
            print(results.summary())

        return results

    def plot_results(self, results: SimulationResults, save_path: Optional[str] = None):
        """
        Visualize simulation results as a Gantt-chart timeline.

        Args:
            results: SimulationResults from run_simulation
            save_path: Optional path to save figure
        """
        return plot_simulation_results(results, save_path)

