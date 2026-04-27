"""Parameter Space Interpolation Strategy (Section VI-A).

Addresses both Problem 1 and Problem 2. Pre-generates audio at all grid points
offline, then uses N-linear interpolation to blend between them in real-time.
"""

import numpy as np
import time
import itertools
from typing import List, Dict, Tuple, Optional

from .base import MusicGenBase, PerformanceMetrics
from .simulation import UserEvent, StrategySimulator


class ParameterSpaceInterpolation(MusicGenBase):
    """
    Section VI-A: Parameter Space Interpolation
    Addresses: Both Problem 1 and Problem 2

    Pre-generate audio at all grid points offline, then use N-linear interpolation
    to blend between them in real-time.

    Supports arbitrary N-dimensional grids with any number of values per dimension:
    - 2D grid (e.g., mood x genre): bilinear interpolation between 4 corners
    - 3D grid (e.g., mood x genre x tempo): trilinear interpolation between 8 corners
    - ND grid: N-linear interpolation between 2^N corners

    Cache size = product of values per dimension (e.g., 3x4x3 = 36 entries)

    Real-time interpolation uses amplitude-weighted blending. For higher quality,
    spectral morphing or phase-vocoder techniques could be used instead.
    """

    SETUP_ACTIONS = {"define_grid"}
    IMMEDIATE_ACTIONS = {"set_position"}

    def __init__(self, model_name: str = "facebook/musicgen-small",
                 shared_model: Optional[Tuple] = None):
        super().__init__(model_name, shared_model=shared_model)
        self.cache = {}
        self._parameter_grid = {}

    def handle_instant_event(self, event, pre_generated, buffer_duration):
        if event.action == "set_position":
            return self._resolve_position(event.payload)
        return None

    def _resolve_position(self, position_params):
        """Interpolate audio at a position from the cached parameter grid."""
        if not self.cache:
            return None

        grid = self._parameter_grid
        if not grid:
            # Reconstruct grid from cache keys
            cache_keys = list(self.cache.keys())
            if cache_keys:
                n_dims = len(cache_keys[0])
                grid_values = [sorted(set(k[i] for k in cache_keys)) for i in range(n_dims)]
                grid = {f"dim{i}": vals for i, vals in enumerate(grid_values)}
            else:
                return None

        if grid:
            result = self.interpolate_realtime(position_params, grid)
            return result[0] if isinstance(result, tuple) else result

        cache_keys = list(self.cache.keys())
        if cache_keys:
            return self.cache[cache_keys[0]]
        return None

    def handle_generation_event(self, event, pre_generated, buffer_duration, generation_time_override=None):
        if event.action == "define_grid":
            self._parameter_grid = event.payload
            total_entries = 1
            for values in event.payload.values():
                total_entries *= len(values)
            if generation_time_override is not None:
                time.sleep(generation_time_override * total_entries)
            else:
                self.build_parameter_cache(event.payload, buffer_duration=buffer_duration)
            return None
        return super().handle_generation_event(event, pre_generated, buffer_duration, generation_time_override)

    def build_parameter_cache(self,
                            parameter_grid: Dict[str, List[str]],
                            buffer_duration: float = 5.0) -> List[PerformanceMetrics]:
        """
        Build cache of audio at parameter grid points

        Args:
            parameter_grid: Dict mapping parameter names to lists of values
                          e.g., {"mood": ["calm", "energetic"], "genre": ["jazz", "rock"]}
            buffer_duration: Duration of each cached buffer

        Returns:
            List of metrics from cache generation
        """
        print(f"\n{'='*60}")
        print(f"PARAMETER SPACE INTERPOLATION (Section VI-A)")
        print(f"Building parameter cache...")
        print(f"{'='*60}\n")

        all_metrics = []

        # Generate all combinations
        param_names = list(parameter_grid.keys())
        param_values = list(parameter_grid.values())

        total_combinations = np.prod([len(v) for v in param_values])
        print(f"Generating {total_combinations} cache entries...\n")

        for i, combination in enumerate(itertools.product(*param_values)):
            # Create prompt from combination
            prompt_parts = [f"{name}: {val}" for name, val in zip(param_names, combination)]
            prompt = ", ".join(prompt_parts)

            print(f"Cache entry {i+1}/{total_combinations}: '{prompt}'")
            audio, metrics = self.generate_buffer(prompt, buffer_duration)

            # Store in cache
            cache_key = tuple(combination)
            self.cache[cache_key] = audio

            metrics.strategy = "parameter-interpolation (cache generation)"
            all_metrics.append(metrics)
            print(f"  Cached. Rg: {metrics.real_time_ratio:.3f}x\n")

        print(f"Cache built with {len(self.cache)} entries")
        return all_metrics

    def interpolate_realtime(self,
                           param_values: Dict[str, float],
                           parameter_grid: Dict[str, List[str]]) -> Tuple[np.ndarray, PerformanceMetrics]:
        """
        Real-time N-linear interpolation between cached buffers

        Args:
            param_values: Continuous parameter values (0-1 range)
                         e.g., {"mood": 0.3, "genre": 0.7}
            parameter_grid: Original grid used for cache

        Returns:
            Tuple of (interpolated_audio, metrics)
        """
        print(f"\nReal-time interpolation with params: {param_values}")

        start_time = time.time()

        # Get ordered parameter names matching grid order
        param_names = list(parameter_grid.keys())

        # Compute interpolation indices and weights for each dimension
        dim_info = []  # List of (low_idx, high_idx, alpha) per dimension
        for name in param_names:
            values = parameter_grid[name]
            t = param_values.get(name, 0.0)
            low_idx, high_idx, alpha = self._get_interpolation_indices(t, len(values))
            dim_info.append((values[low_idx], values[high_idx], alpha))

        # Find all 2^N corners of the interpolation hypercube and their weights
        corners_and_weights = self._get_hypercube_corners_and_weights(dim_info)

        # Blend audio from all corners
        interpolated = self._blend_audio_weighted(corners_and_weights)

        interpolation_time = time.time() - start_time
        audio_duration = len(interpolated) / self.sample_rate

        metrics = PerformanceMetrics(
            generation_time=interpolation_time,
            audio_duration=audio_duration,
            buffer_length=audio_duration,
            real_time_ratio=audio_duration / interpolation_time if interpolation_time > 0 else float('inf'),
            control_latency=interpolation_time,  # Sub-millisecond!
            strategy="parameter-interpolation (real-time)"
        )

        print(f"Interpolation time: {interpolation_time*1000:.2f}ms (sub-buffer control!)")
        print(f"Blended {len(corners_and_weights)} corners")

        return interpolated, metrics

    def _get_interpolation_indices(self, t: float, num_values: int) -> Tuple[int, int, float]:
        """
        Map continuous value t in [0,1] to grid indices and interpolation factor.

        Args:
            t: Continuous parameter value in [0, 1]
            num_values: Number of discrete values in this dimension

        Returns:
            Tuple of (low_index, high_index, alpha) where alpha is blend factor
        """
        t = np.clip(t, 0.0, 1.0)

        if num_values == 1:
            return 0, 0, 0.0

        # Scale t to the index range [0, num_values - 1]
        scaled = t * (num_values - 1)
        low_idx = int(np.floor(scaled))
        high_idx = int(np.ceil(scaled))

        # Clamp indices
        low_idx = min(low_idx, num_values - 1)
        high_idx = min(high_idx, num_values - 1)

        # Interpolation factor (0 = low, 1 = high)
        alpha = scaled - low_idx if low_idx != high_idx else 0.0

        return low_idx, high_idx, alpha

    def _get_hypercube_corners_and_weights(self,
                                           dim_info: List[Tuple[str, str, float]]) -> List[Tuple[Tuple, float]]:
        """
        Generate all 2^N corners of the interpolation hypercube with N-linear weights.

        Args:
            dim_info: List of (low_value, high_value, alpha) per dimension

        Returns:
            List of (cache_key, weight) tuples
        """
        n_dims = len(dim_info)
        corners_and_weights = []

        # Iterate over all 2^N combinations (each dimension picks low or high)
        for bits in itertools.product([0, 1], repeat=n_dims):
            # Build cache key by selecting low (0) or high (1) value per dimension
            cache_key = tuple(
                dim_info[d][bits[d]]  # bits[d] selects low_value (0) or high_value (1)
                for d in range(n_dims)
            )

            # Compute N-linear interpolation weight
            # Weight = product of (1-alpha) for low and alpha for high
            weight = 1.0
            for d in range(n_dims):
                alpha = dim_info[d][2]  # Get alpha for this dimension
                if bits[d] == 0:
                    weight *= (1.0 - alpha)
                else:
                    weight *= alpha

            if weight > 0 and cache_key in self.cache:
                corners_and_weights.append((cache_key, weight))

        # Normalize weights in case some corners are missing from cache
        total_weight = sum(w for _, w in corners_and_weights)
        if total_weight > 0:
            corners_and_weights = [(k, w / total_weight) for k, w in corners_and_weights]

        return corners_and_weights

    def _blend_audio_weighted(self, corners_and_weights: List[Tuple[Tuple, float]],
                               method: str = "spectral") -> np.ndarray:
        """
        Blend audio from corners using computed weights.

        Args:
            corners_and_weights: List of (cache_key, weight) tuples
            method: Blending method
                - "amplitude": Simple waveform mixing (fast, but phase issues)
                - "spectral": Magnitude interpolation with phase from dominant source
                              (better timbral blending, closer to NSynth concept)

        Returns:
            Blended audio array
        """
        if not corners_and_weights:
            first_key = next(iter(self.cache.keys()))
            return self.cache[first_key].copy()

        if method == "amplitude":
            return self._blend_amplitude(corners_and_weights)
        else:
            return self._blend_spectral(corners_and_weights)

    def _blend_amplitude(self, corners_and_weights: List[Tuple[Tuple, float]]) -> np.ndarray:
        """Simple amplitude-weighted mixing (original naive approach)"""
        first_key = corners_and_weights[0][0]
        blended = np.zeros_like(self.cache[first_key])

        for cache_key, weight in corners_and_weights:
            audio = self.cache[cache_key]
            min_len = min(len(blended), len(audio))
            blended[:min_len] += audio[:min_len] * weight

        return blended

    def _blend_spectral(self, corners_and_weights: List[Tuple[Tuple, float]]) -> np.ndarray:
        """
        Spectral magnitude interpolation with phase from highest-weighted source.

        This is closer to NSynth's latent interpolation concept:
        - Interpolate magnitude spectra (captures timbral characteristics)
        - Use phase from dominant source (avoids phase cancellation)

        For even better results, consider:
        - Phase vocoder with phase unwrapping
        - Griffin-Lim for phase reconstruction
        - Learning a latent space like NSynth did
        """
        from scipy import signal as sig

        # Find common length
        min_len = min(len(self.cache[k]) for k, _ in corners_and_weights)

        # STFT parameters
        nperseg = 2048
        noverlap = nperseg // 4

        # Compute STFTs and accumulate weighted magnitudes
        blended_magnitude = None
        dominant_phase = None
        max_weight = 0

        for cache_key, weight in corners_and_weights:
            audio = self.cache[cache_key][:min_len]

            # Compute STFT
            f, t, Zxx = sig.stft(audio, fs=self.sample_rate,
                                  nperseg=nperseg, noverlap=noverlap)

            magnitude = np.abs(Zxx)
            phase = np.angle(Zxx)

            # Accumulate weighted magnitudes
            if blended_magnitude is None:
                blended_magnitude = magnitude * weight
            else:
                blended_magnitude += magnitude * weight

            # Keep phase from highest-weighted source
            if weight > max_weight:
                max_weight = weight
                dominant_phase = phase

        # Reconstruct complex STFT from blended magnitude + dominant phase
        blended_stft = blended_magnitude * np.exp(1j * dominant_phase)

        # Inverse STFT
        _, blended = sig.istft(blended_stft, fs=self.sample_rate,
                                nperseg=nperseg, noverlap=noverlap)

        return blended.astype(np.float32)


def create_param_space_timeline() -> List[UserEvent]:
    """
    Timeline for Parameter Space Interpolation Strategy.
    User defines prompt grid, system pre-generates cache.
    Knobs provide continuous control during performance.
    """
    return [
        # Define the parameter grid
        UserEvent(0.0, "define_grid", {
            "mood": ["dark, ominous", "neutral, balanced", "bright, uplifting"],
            "energy": ["calm, minimal", "moderate, flowing", "intense, driving"],
            "texture": ["sparse, open", "full, rich"]
        }),
        # Start at origin (dark, calm, sparse)
        UserEvent(0.0, "set_position", {"mood": 0.0, "energy": 0.0, "texture": 0.0}),
        # Gradual sweep through mood
        UserEvent(3.0, "set_position", {"mood": 0.33, "energy": 0.0, "texture": 0.0}),
        UserEvent(6.0, "set_position", {"mood": 0.66, "energy": 0.0, "texture": 0.0}),
        UserEvent(9.0, "set_position", {"mood": 1.0, "energy": 0.0, "texture": 0.0}),
        # Increase energy
        UserEvent(12.0, "set_position", {"mood": 1.0, "energy": 0.5, "texture": 0.0}),
        UserEvent(15.0, "set_position", {"mood": 1.0, "energy": 1.0, "texture": 0.0}),
        # Add texture
        UserEvent(18.0, "set_position", {"mood": 1.0, "energy": 1.0, "texture": 1.0}),
        # Jump to opposite corner
        UserEvent(21.0, "set_position", {"mood": 0.0, "energy": 0.0, "texture": 0.0}),
        # Rapid oscillation (simulating LFO)
        UserEvent(24.0, "set_position", {"mood": 0.0, "energy": 0.5, "texture": 0.5}),
        UserEvent(24.3, "set_position", {"mood": 1.0, "energy": 0.5, "texture": 0.5}),
        UserEvent(24.6, "set_position", {"mood": 0.0, "energy": 0.5, "texture": 0.5}),
        UserEvent(24.9, "set_position", {"mood": 1.0, "energy": 0.5, "texture": 0.5}),
        # Settle
        UserEvent(28.0, "set_position", {"mood": 0.5, "energy": 0.3, "texture": 0.5}),
    ]

