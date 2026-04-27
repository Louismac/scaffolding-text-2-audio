"""MelodyRNN Looping Strategy.

Uses Magenta's MelodyRNN to generate note sequences.  Each user action
continues the melody from the last generation.  Audio output is placeholder
zeros sized to match the note-sequence duration at the configured BPM;
the actual NoteSequence objects are stored on ``generated_sequences`` for
downstream use (MIDI export, synthesis, etc.).

Requires: ``pip install magenta note-seq``
"""

import numpy as np
import time
from typing import List, Dict, Tuple, Optional

from .base import MusicGenBase
from .simulation import UserEvent, StrategySimulator


class MelodyRNNStrategy(MusicGenBase):
    """
    Looping strategy backed by Magenta's MelodyRNN.

    Each ``continue_melody`` event generates a new phrase that continues
    from the previous one.  The returned audio buffer is zeros whose
    length matches the generated note count at the configured BPM.
    Generated NoteSequence protobuf objects accumulate in
    ``self.generated_sequences``.

    The current buffer loops in the simulator while the next continuation
    is being generated, exactly like the loop-based strategy.
    """

    def __init__(self,
                 bpm: float = 120.0,
                 steps_per_quarter: int = 4,
                 sample_rate: int = 32000,
                 bundle_path: Optional[str] = "mono_rnn.mag",
                 primer_melody: Optional[List[int]] = None):
        """
        Args:
            bpm: Beats per minute — controls step duration and output length.
            steps_per_quarter: Quantisation resolution (4 = 16th-notes).
            sample_rate: Audio sample rate for the placeholder buffer.
            bundle_path: Path to a ``.mag`` bundle file.  If *None* the
                generator is left uninitialised and generation falls back
                to a no-op (useful for simulation testing without magenta).
            primer_melody: Starting MIDI pitches (e.g. ``[60, 62, 64]``).
                Defaults to a single middle-C.
        """
        # Skip MusicGenBase.__init__ — we don't use MusicGen.
        self.sample_rate = sample_rate
        self.frame_rate = 50  # compatibility attribute

        self.bpm = bpm
        self.steps_per_quarter = steps_per_quarter
        self.step_duration = 60.0 / bpm / steps_per_quarter

        self._primer_melody = primer_melody or [60]
        self._generator = None
        self._current_sequence = None
        self._last_end_time = 0.0
        self.generated_sequences: list = []

        self._load_model(bundle_path)
        self._initialize_sequence()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self, bundle_path: Optional[str]) -> None:
        """Load the MelodyRNN bundle.  Silently skips if magenta is absent."""
        if bundle_path is None:
            return
        try:
            from magenta.models.melody_rnn import melody_rnn_sequence_generator
            from magenta.models.shared import sequence_generator_bundle
            print("1")
            bundle = sequence_generator_bundle.read_bundle_file(
                "/home/louis/Documents/notebooks/buffers/scaffolding/strategies/mono_rnn.mag")
            print("2")
            generator_map = melody_rnn_sequence_generator.get_generator_map()
            print("3")
            generator_id = bundle.generator_details.id
            print("4")
            self._generator = generator_map[generator_id](
                checkpoint=None, bundle=bundle)
            print("5")
            self._generator.initialize()
            print("6")
            print(f"MelodyRNN loaded: {generator_id} from {bundle_path}")
        except ImportError:
            print("magenta / note-seq not installed — "
                  "MelodyRNN generation disabled (mock mode)")

    # ------------------------------------------------------------------
    # Sequence helpers
    # ------------------------------------------------------------------

    def _initialize_sequence(self) -> None:
        """Build the primer NoteSequence from ``_primer_melody``."""
        try:
            from note_seq.protobuf import music_pb2
        except ImportError:
            self._current_sequence = None
            self._last_end_time = len(self._primer_melody) * self.step_duration
            return

        seq = music_pb2.NoteSequence()
        seq.tempos.add(qpm=self.bpm)

        for i, pitch in enumerate(self._primer_melody):
            if pitch > 0:  # <= 0 treated as rest
                note = seq.notes.add()
                note.start_time = i * self.step_duration
                note.end_time = (i + 1) * self.step_duration
                note.pitch = pitch
                note.velocity = 80
                note.instrument = 0

        seq.total_time = len(self._primer_melody) * self.step_duration
        self._current_sequence = seq
        self._last_end_time = seq.total_time

    def _generate_continuation(self,
                               num_steps: int,
                               temperature: float) -> Tuple[object, float]:
        """Run MelodyRNN to extend the current sequence.

        Returns:
            ``(generated_sequence, duration_seconds)``
        """
        from note_seq.protobuf import generator_pb2

        total_seconds = num_steps * self.step_duration
        end_time = self._last_end_time + total_seconds

        opts = generator_pb2.GeneratorOptions()
        # temperature skipped — protobuf 4.x incompatible with map field API
        opts.generate_sections.add(
            start_time=self._last_end_time,
            end_time=end_time)

        sequence = self._generator.generate(
            self._current_sequence, opts)

        self._current_sequence = sequence
        self._last_end_time = end_time
        self.generated_sequences.append(sequence)

        return sequence, total_seconds

    # ------------------------------------------------------------------
    # Simulation protocol
    # ------------------------------------------------------------------

    def _steps_to_seconds(self, num_steps: int) -> float:
        return num_steps * self.step_duration

    def handle_generation_event(self, event, pre_generated, buffer_duration,
                                generation_time_override=None):
        print(f"handle_generation_event {event} {generation_time_override}")
        if event.action != "continue_melody":
            return super().handle_generation_event(
                event, pre_generated, buffer_duration,
                generation_time_override)

        num_steps = event.payload.get("num_steps", 32)
        temperature = event.payload.get("temperature", 1.0)

        # Optional mid-performance primer reset
        primer = event.payload.get("primer")
        if primer is not None:
            self._primer_melody = primer
            self._initialize_sequence()

        duration = self._steps_to_seconds(num_steps)

        if generation_time_override is not None:
            time.sleep(generation_time_override)
            return np.zeros(int(duration * self.sample_rate))

        if self._generator is None:
            # Mock mode — simulate generation latency proportional to steps
            mock_time = num_steps * self.step_duration * 0.5
            time.sleep(mock_time)
            return np.zeros(int(duration * self.sample_rate))

        start = time.time()
        print(f"MelodyRNN generation: _generate_continuation()")
        _seq, duration = self._generate_continuation(num_steps, temperature)
        gen_time = time.time() - start
        print(f"MelodyRNN generation: {num_steps} steps in {gen_time:.3f}s")
        return np.zeros(int(duration * self.sample_rate))

    def reset_simulation_state(self):
        self._initialize_sequence()
        self.generated_sequences.clear()

    def get_playback_duration(self, buffer_duration):
        # Default phrase length (one bar of 4/4 at current BPM)
        return self._steps_to_seconds(
            4 * self.steps_per_quarter)  # one bar


# ----------------------------------------------------------------------
# Timeline
# ----------------------------------------------------------------------

def create_melody_rnn_timeline(bpm: float = 120.0,
                               steps_per_quarter: int = 4) -> List[UserEvent]:
    """
    Example performance timeline for MelodyRNN.

    Generates successive melody continuations with varying temperature
    and phrase lengths.  Event times are aligned to bar boundaries.
    """
    step = 60.0 / bpm / steps_per_quarter
    bar = 4 * steps_per_quarter * step  # one bar of 4/4

    return [
        # First phrase — one bar, steady
        UserEvent(0.0, "continue_melody",
                  {"num_steps": 4 * steps_per_quarter, "temperature": 1.0}),
        # Second bar — slightly more adventurous
        UserEvent(bar, "continue_melody",
                  {"num_steps": 4 * steps_per_quarter, "temperature": 1.2}),
        # Double-length phrase, cooler
        UserEvent(bar * 2, "continue_melody",
                  {"num_steps": 8 * steps_per_quarter, "temperature": 0.8}),
        # Back to single bar, hot
        UserEvent(bar * 4, "continue_melody",
                  {"num_steps": 4 * steps_per_quarter, "temperature": 1.5}),
        # Reset with a new primer, calm
        UserEvent(bar * 5, "continue_melody", {
            "num_steps": 4 * steps_per_quarter,
            "temperature": 1.0,
            "primer": [60, 64, 67, 72],
        }),
        # Continue from new primer
        UserEvent(bar * 6, "continue_melody",
                  {"num_steps": 4 * steps_per_quarter, "temperature": 1.1}),
        UserEvent(bar * 7, "continue_melody",
                  {"num_steps": 4 * steps_per_quarter, "temperature": 1.0}),
    ]


# ----------------------------------------------------------------------
# Legacy StrategySimulator wrapper
# ----------------------------------------------------------------------

class MelodyRNNStrategySimulator(StrategySimulator):
    """
    Simulator for MelodyRNN strategy.
    Audio loops the current buffer until the next continuation is ready.
    """

    def __init__(self, strategy: MelodyRNNStrategy,
                 buffer_duration: float = 4.0):
        super().__init__(strategy, buffer_duration)
        self.is_looping = True
        self.temperature = 1.0
        self.num_steps = 4 * strategy.steps_per_quarter  # one bar

    def handle_event(self, event: UserEvent,
                     generation_time_override: Optional[float] = None
                     ) -> Tuple[Optional[float], str]:
        if event.action == "continue_melody":
            num_steps = event.payload.get("num_steps", self.num_steps)
            temperature = event.payload.get("temperature", self.temperature)
            self.temperature = temperature
            self.num_steps = num_steps

            duration = num_steps * self.strategy.step_duration

            start = time.time()
            self.strategy.handle_generation_event(
                event, {}, self.buffer_duration, generation_time_override)
            gen_time = time.time() - start

            return (gen_time,
                    f"Generated {num_steps} steps ({duration:.1f}s) "
                    f"temp={temperature}")

        return None, f"Unknown action: {event.action}"

    def get_playback_behavior(self) -> str:
        return "looping (current melody loops until new continuation ready)"
