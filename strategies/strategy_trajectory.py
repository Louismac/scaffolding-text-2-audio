"""Trajectory Pre-Generation Strategy (Section IV-C).

Addresses Problem 2 (non-real-time generation) by pre-generating a branching
tree of possible continuations. Optionally uses MusicGen-Melody for
audio-conditioned continuation where children "hear" their parent audio.
"""

import torch
import numpy as np
import time
from typing import List, Dict, Tuple, Optional

from .base import MusicGenBase, PerformanceMetrics, load_musicgen_melody_model
from .simulation import UserEvent, StrategySimulator


class TrajectoryPreGeneration(MusicGenBase):
    """
    Section IV-C: Trajectory Pre-Generation
    Addresses: Problem 2 (Non-real-time generation)

    Pre-generate multiple possible continuations from each buffer,
    creating a branching tree where performers choose paths.

    Each depth level uses a DIFFERENT modifier dimension (energy, texture, mood, etc.)
    so prompts accumulate meaningful combinations without repetition:
    - Depth 1: energy ("low energy" / "medium energy" / "high energy")
    - Depth 2: texture ("sparse" / "layered" / "dense")
    - Depth 3: mood ("darker" / "neutral" / "brighter")
    etc.

    At leaf nodes, audio loops until user explicitly requests extension or
    navigates elsewhere. Bidirectional navigation via select_parent.

    Optionally uses MusicGen-Melody for audio-conditioned continuation.
    """

    # Modifier dimensions - each depth level uses a different dimension
    MODIFIER_PRESETS = {
        "energy": [
            "low energy, sparse, minimal",
            "medium energy, balanced",
            "high energy, intense, driving",
        ],
        "texture": [
            "sparse texture, minimal elements",
            "layered texture, moderate density",
            "dense texture, complex, full",
        ],
        "mood": [
            "darker, more ominous",
            "neutral, balanced",
            "brighter, more uplifting",
        ],
        "rhythm": [
            "less rhythmic, ambient",
            "subtle groove, gentle pulse",
            "stronger rhythm, driving beat",
        ],
        "development": [
            "introducing new elements",
            "developing existing themes",
            "stripping back, deconstructing",
        ],
    }

    # Default sequence of dimensions to use at each depth level
    DEFAULT_DEPTH_SEQUENCE = ["energy", "texture", "mood", "rhythm", "development"]

    SETUP_ACTIONS = {"build_tree"}
    BUFFER_SWITCH_ACTIONS = {"play_root", "select_branch", "select_parent", "extend_tree"}

    def __init__(self, model_name: str = "facebook/musicgen-small",
                 shared_model: Optional[Tuple] = None,
                 depth_sequence: Optional[List[str]] = None,
                 use_audio_conditioning: bool = False,
                 melody_model_name: str = "facebook/musicgen-melody",
                 conditioning_duration: float = 2.0):
        """
        Args:
            model_name: MusicGen model to use (for non-conditioned generation)
            shared_model: Optional shared model tuple
            depth_sequence: Sequence of modifier dimensions to use at each depth level.
                           e.g., ["energy", "texture", "mood"] means:
                           - Depth 1 branches by energy
                           - Depth 2 branches by texture
                           - Depth 3 branches by mood
                           Defaults to ["energy", "texture", "mood", "rhythm", "development"]
            use_audio_conditioning: If True, use MusicGen-Melody for audio-conditioned
                                   continuation (children "hear" parent audio)
            melody_model_name: Melody model to use when audio conditioning is enabled
            conditioning_duration: Seconds of parent audio tail to use for conditioning
        """
        super().__init__(model_name, shared_model=shared_model)

        self.depth_sequence = depth_sequence or self.DEFAULT_DEPTH_SEQUENCE

        # Validate all dimensions exist
        for dim in self.depth_sequence:
            if dim not in self.MODIFIER_PRESETS:
                raise ValueError(f"Unknown modifier dimension: {dim}. "
                               f"Available: {list(self.MODIFIER_PRESETS.keys())}")

        # For backwards compatibility, branch_modifiers is the first depth's modifiers
        self.branch_modifiers = self.MODIFIER_PRESETS[self.depth_sequence[0]]

        self.base_seed = 42
        self.use_audio_conditioning = use_audio_conditioning
        self.conditioning_duration = conditioning_duration

        # Load melody model if audio conditioning is enabled
        if use_audio_conditioning:
            print("Audio conditioning enabled - loading MusicGen-Melody model...")
            self.melody_model, self.melody_processor, _ = load_musicgen_melody_model(melody_model_name)
            self.melody_model.to(self.device)
            # Melody model uses 32kHz sample rate
            self.melody_sample_rate = 32000
        else:
            self.melody_model = None
            self.melody_processor = None
            self.melody_sample_rate = None

    def handle_instant_event(self, event, pre_generated, buffer_duration):
        action = event.action
        payload = event.payload

        if action == "play_root":
            tree = pre_generated.get("_tree")
            if tree is not None:
                pre_generated["_current_node"] = tree
                return tree.get("audio")

        elif action == "select_parent":
            current_node = pre_generated.get("_current_node")
            if current_node:
                parent = current_node.get("parent")
                if parent is not None:
                    pre_generated["_current_node"] = parent
                    return parent.get("audio")
                return current_node.get("audio")

        elif action == "extend_tree":
            current_node = pre_generated.get("_current_node")
            if current_node and not current_node.get("children"):
                self.extend_node(current_node, duration=buffer_duration)
                children = current_node.get("children", [])
                if children:
                    modifier = payload.get("modifier", "") if isinstance(payload, dict) else ""
                    selected_child = None
                    if modifier:
                        for child in children:
                            child_mod = child.get("modifier", "") or ""
                            if modifier.lower() in child_mod.lower():
                                selected_child = child
                                break
                    if selected_child is None:
                        selected_child = children[0]
                    pre_generated["_current_node"] = selected_child
                    return selected_child.get("audio")
                return current_node.get("audio")
            elif current_node:
                return current_node.get("audio")

        elif action == "select_branch":
            current_node = pre_generated.get("_current_node")
            if current_node:
                children = current_node.get("children", [])
                modifier = payload.get("modifier", "") if isinstance(payload, dict) else ""
                selected_child = None

                if children and modifier:
                    for child in children:
                        child_mod = child.get("modifier", "") or ""
                        if modifier.lower() in child_mod.lower():
                            selected_child = child
                            break

                if selected_child is None and children:
                    branch_idx = payload if isinstance(payload, int) else 0
                    if isinstance(payload, dict):
                        branch_idx = payload.get("index", 0)
                    if 0 <= branch_idx < len(children):
                        selected_child = children[branch_idx]
                    else:
                        selected_child = children[0]

                if selected_child:
                    pre_generated["_current_node"] = selected_child
                    if not selected_child.get("children"):
                        self.extend_node(selected_child, duration=buffer_duration)
                    return selected_child.get("audio")
                else:
                    if not children:
                        self.extend_node(current_node, duration=buffer_duration)
                    return current_node.get("audio")

        return None

    def handle_generation_event(self, event, pre_generated, buffer_duration, generation_time_override=None):
        if event.action == "build_tree":
            payload = event.payload
            prompt = payload.get("prompt", "ambient electronic")
            depth = payload.get("depth", 2)
            depth_sequence = payload.get("depth_sequence", self.DEFAULT_DEPTH_SEQUENCE)
            buf_dur = payload.get("buffer_duration", 5.0)

            if generation_time_override is not None:
                # Calculate total nodes for mock timing
                total_nodes = 1
                cumulative = 1
                for d in range(depth):
                    dim = depth_sequence[d % len(depth_sequence)]
                    num_branches = len(self.MODIFIER_PRESETS.get(dim, []))
                    cumulative *= num_branches
                    total_nodes += cumulative
                time.sleep(generation_time_override * total_nodes)
            else:
                tree, _ = self.generate_branching_tree(
                    prompt, depth=depth, depth_sequence=depth_sequence, buffer_duration=buf_dur
                )
                pre_generated["_tree"] = tree
                pre_generated["_current_node"] = tree
            return None

        return super().handle_generation_event(event, pre_generated, buffer_duration, generation_time_override)

    def get_modifiers_for_depth(self, depth_level: int) -> List[str]:
        """Get the modifier set for a given depth level (1-indexed)."""
        if depth_level <= 0:
            return []
        idx = (depth_level - 1) % len(self.depth_sequence)
        dimension = self.depth_sequence[idx]
        return self.MODIFIER_PRESETS[dimension]

    def get_dimension_for_depth(self, depth_level: int) -> str:
        """Get the dimension name for a given depth level (1-indexed)."""
        if depth_level <= 0:
            return "root"
        idx = (depth_level - 1) % len(self.depth_sequence)
        return self.depth_sequence[idx]

    def generate_conditioned_buffer(self,
                                    prompt: str,
                                    conditioning_audio: np.ndarray,
                                    duration: float = 5.0,
                                    guidance_scale: float = 3.0) -> Tuple[np.ndarray, PerformanceMetrics]:
        """
        Generate audio conditioned on a reference audio segment.

        Uses MusicGen-Melody to generate audio that continues from / is influenced by
        the conditioning audio, while following the text prompt for style direction.

        Args:
            prompt: Text description for style/direction
            conditioning_audio: Reference audio to condition on (numpy array)
            duration: Duration to generate in seconds
            guidance_scale: Classifier-free guidance scale

        Returns:
            Tuple of (audio_array, performance_metrics)
        """
        if self.melody_model is None:
            raise RuntimeError("Audio conditioning requires use_audio_conditioning=True")

        max_new_tokens = int(duration * self.frame_rate)

        # Resample conditioning audio to melody model's sample rate if needed
        if self.sample_rate != self.melody_sample_rate:
            from scipy import signal
            num_samples = int(len(conditioning_audio) * self.melody_sample_rate / self.sample_rate)
            conditioning_audio = signal.resample(conditioning_audio, num_samples)

        # Prepare inputs with audio conditioning
        inputs = self.melody_processor(
            audio=conditioning_audio,
            sampling_rate=self.melody_sample_rate,
            text=[prompt],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        # Generate
        start_time = time.time()

        with torch.no_grad():
            audio_values = self.melody_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                guidance_scale=guidance_scale,
            )

        generation_time = time.time() - start_time

        # Convert to numpy
        audio_array = audio_values[0, 0].cpu().numpy()

        # Resample back to original sample rate if needed
        if self.sample_rate != self.melody_sample_rate:
            num_samples = int(len(audio_array) * self.sample_rate / self.melody_sample_rate)
            audio_array = signal.resample(audio_array, num_samples)

        actual_duration = len(audio_array) / self.sample_rate

        metrics = PerformanceMetrics(
            generation_time=generation_time,
            audio_duration=actual_duration,
            buffer_length=actual_duration,
            real_time_ratio=actual_duration / generation_time,
            control_latency=actual_duration,
            strategy="trajectory-pre-generation (audio-conditioned)"
        )

        return audio_array, metrics

    def generate_branching_tree(self,
                               base_prompt: str,
                               depth: int = 2,
                               depth_sequence: Optional[List[str]] = None,
                               buffer_duration: float = 5.0,
                               vary_seed: bool = True,
                               vary_guidance: bool = True) -> Tuple[Dict, List[PerformanceMetrics]]:
        """
        Generate tree of possible continuations with different modifier dimensions per depth.

        Each depth level uses a different modifier dimension (energy, texture, mood, etc.)
        so prompts accumulate meaningful combinations:
        - Root: "ambient electronic"
        - Depth 1 (energy): "ambient electronic, high energy, intense"
        - Depth 2 (texture): "ambient electronic, high energy, intense, dense texture"

        At leaves, audio loops until user explicitly requests extension.
        Supports bidirectional navigation via parent references.

        Args:
            base_prompt: Starting prompt (e.g., "ambient electronic")
            depth: Initial tree depth (can be extended dynamically)
            depth_sequence: Override which dimensions to use at each depth.
                           Defaults to instance's depth_sequence.
            buffer_duration: Duration of each buffer
            vary_seed: Use different seeds per branch for audio variation
            vary_guidance: Add slight guidance scale variation (+/-0.3)

        Returns:
            Tuple of (tree_structure, metrics_list)
        """
        sequence = depth_sequence or self.depth_sequence

        # Calculate total buffers (product of branches at each level)
        total_buffers = 0
        cumulative = 1
        for d in range(1, depth + 1):
            dim = sequence[(d - 1) % len(sequence)]
            num_branches = len(self.MODIFIER_PRESETS[dim])
            cumulative *= num_branches
            total_buffers += cumulative

        print(f"\n{'='*60}")
        print(f"TRAJECTORY PRE-GENERATION STRATEGY (Section IV-C)")
        print(f"Audio conditioning: {'ENABLED' if self.use_audio_conditioning else 'DISABLED'}")
        if self.use_audio_conditioning:
            print(f"Conditioning duration: {self.conditioning_duration}s from parent tail")
        print(f"Initial depth: {depth}")
        print(f"Total buffers to generate: {total_buffers}")
        print(f"(Tree can be extended dynamically during performance)")
        print(f"\nDepth dimensions:")
        for d in range(1, depth + 1):
            dim = sequence[(d - 1) % len(sequence)]
            mods = self.MODIFIER_PRESETS[dim]
            print(f"  Depth {d} [{dim}]: {len(mods)} branches")
            for mod in mods:
                print(f"    - {mod[:40]}...")
        print(f"{'='*60}\n")

        all_metrics = []

        # Generate root audio first (unconditional)
        print(f"Generating root: '{base_prompt[:40]}...'")
        if vary_seed:
            torch.manual_seed(self.base_seed)
        root_audio, root_metrics = self.generate_buffer(base_prompt, buffer_duration)
        root_metrics.strategy = "trajectory-pre-generation (root)"
        all_metrics.append(root_metrics)

        # Generate tree structure with root audio as starting point
        tree = self._generate_tree_recursive(
            base_prompt=base_prompt,
            parent_audio=root_audio,
            parent_node=None,  # Root has no parent
            depth=depth,
            depth_sequence=sequence,
            current_depth=0,
            duration=buffer_duration,
            metrics_list=all_metrics,
            node_id=0,
            vary_seed=vary_seed,
            vary_guidance=vary_guidance,
        )

        # Store root audio and metadata in tree
        tree["audio"] = root_audio
        tree["parent"] = None  # Root has no parent
        tree["_buffer_duration"] = buffer_duration
        tree["_depth_sequence"] = sequence
        tree["_vary_seed"] = vary_seed
        tree["_vary_guidance"] = vary_guidance

        return tree, all_metrics

    def _get_conditioning_segment(self, audio: np.ndarray) -> np.ndarray:
        """Extract the tail segment of audio to use for conditioning."""
        conditioning_samples = int(self.conditioning_duration * self.sample_rate)
        if len(audio) <= conditioning_samples:
            return audio
        return audio[-conditioning_samples:]

    def _generate_tree_recursive(self,
                                 base_prompt: str,
                                 parent_audio: Optional[np.ndarray],
                                 parent_node: Optional[Dict],
                                 depth: int,
                                 depth_sequence: List[str],
                                 current_depth: int,
                                 duration: float,
                                 metrics_list: List,
                                 node_id: int,
                                 vary_seed: bool,
                                 vary_guidance: bool) -> Dict:
        """Recursively generate tree with different modifier dimensions per depth.

        Each depth level uses a different modifier dimension (energy, texture, mood, etc.)
        so prompts accumulate meaningful combinations.

        Each node stores a reference to its parent for bidirectional navigation.
        """
        level = current_depth  # For display purposes

        if depth == 0:
            return {
                "prompt": base_prompt,
                "audio": None,
                "children": [],
                "modifier": None,
                "dimension": None,
                "level": level,
                "parent": parent_node,
                "node_id": node_id,
            }

        node = {
            "prompt": base_prompt,
            "audio": None,
            "children": [],
            "modifier": None,
            "dimension": None,
            "level": level,
            "parent": parent_node,
            "node_id": node_id,
        }

        # Get modifiers for THIS depth level (different dimension at each level)
        next_depth = current_depth + 1
        dim_idx = (next_depth - 1) % len(depth_sequence)
        dimension = depth_sequence[dim_idx]
        modifiers = self.MODIFIER_PRESETS[dimension]

        # Get conditioning segment from parent audio
        conditioning_audio = None
        if self.use_audio_conditioning and parent_audio is not None:
            conditioning_audio = self._get_conditioning_segment(parent_audio)

        # Generate each branch with its semantic modifier
        for branch_idx, modifier in enumerate(modifiers):
            # Build prompt: base + modifier
            branch_prompt = f"{base_prompt}, {modifier}"

            cond_str = " (conditioned)" if conditioning_audio is not None else ""
            print(f"{'  ' * level}Depth {next_depth} [{dimension}] {modifier[:35]}...{cond_str}")

            # Set seed for reproducible but varied generation
            if vary_seed:
                seed = self.base_seed + (next_depth * 1000) + (node_id * 100) + branch_idx
                torch.manual_seed(seed)

            # Vary guidance slightly for additional variation
            guidance = 3.0
            if vary_guidance:
                guidance += np.random.uniform(-0.3, 0.3)

            # Generate with or without audio conditioning
            if conditioning_audio is not None:
                audio, metrics = self.generate_conditioned_buffer(
                    branch_prompt, conditioning_audio, duration, guidance_scale=guidance
                )
            else:
                audio, metrics = self.generate_buffer(branch_prompt, duration, guidance_scale=guidance)
                metrics.strategy = "trajectory-pre-generation"

            metrics.control_latency = duration  # Latency at decision points
            metrics_list.append(metrics)

            # Recursively generate children from this branch
            child = self._generate_tree_recursive(
                base_prompt=branch_prompt,  # Children inherit the modified prompt
                parent_audio=audio,  # Children are conditioned on this audio
                parent_node=node,  # Reference to parent for bidirectional navigation
                depth=depth - 1,
                depth_sequence=depth_sequence,
                current_depth=next_depth,
                duration=duration,
                metrics_list=metrics_list,
                node_id=node_id * len(modifiers) + branch_idx,
                vary_seed=vary_seed,
                vary_guidance=vary_guidance,
            )
            child["audio"] = audio
            child["modifier"] = modifier
            child["dimension"] = dimension
            node["children"].append(child)

        return node

    def extend_node(self,
                    node: Dict,
                    depth_sequence: Optional[List[str]] = None,
                    duration: float = 5.0,
                    vary_seed: bool = True,
                    vary_guidance: bool = True) -> List[PerformanceMetrics]:
        """
        Dynamically extend a leaf node by generating its children on-the-fly.

        Uses the NEXT modifier dimension in the sequence for the new depth level.
        This allows the tree to grow during performance when the performer
        explicitly requests extension at a leaf.

        Args:
            node: The leaf node to extend
            depth_sequence: Sequence of dimensions (uses instance default if not provided)
            duration: Buffer duration for new children
            vary_seed: Use different seeds per branch
            vary_guidance: Add slight guidance variation

        Returns:
            List of metrics from generating the new children
        """
        if node.get("children"):
            # Node already has children, nothing to do
            return []

        sequence = depth_sequence or self.depth_sequence
        parent_audio = node.get("audio")
        base_prompt = node.get("prompt", "")
        current_level = node.get("level", 0)
        next_level = current_level + 1
        node_id = node.get("node_id", 0)

        # Get modifiers for the NEXT depth level (different dimension)
        dim_idx = (next_level - 1) % len(sequence)
        dimension = sequence[dim_idx]
        modifiers = self.MODIFIER_PRESETS[dimension]

        print(f"\nExtending tree at depth {next_level} [{dimension}]: '{base_prompt[:40]}...'")

        metrics_list = []

        # Get conditioning segment from this node's audio
        conditioning_audio = None
        if self.use_audio_conditioning and parent_audio is not None:
            conditioning_audio = self._get_conditioning_segment(parent_audio)

        # Generate children for this node
        for branch_idx, modifier in enumerate(modifiers):
            branch_prompt = f"{base_prompt}, {modifier}"

            cond_str = " (conditioned)" if conditioning_audio is not None else ""
            print(f"  [{dimension}] {modifier[:35]}...{cond_str}")

            if vary_seed:
                seed = self.base_seed + (next_level * 1000) + (node_id * 100) + branch_idx
                torch.manual_seed(seed)

            guidance = 3.0
            if vary_guidance:
                guidance += np.random.uniform(-0.3, 0.3)

            if conditioning_audio is not None:
                audio, metrics = self.generate_conditioned_buffer(
                    branch_prompt, conditioning_audio, duration, guidance_scale=guidance
                )
            else:
                audio, metrics = self.generate_buffer(branch_prompt, duration, guidance_scale=guidance)
                metrics.strategy = "trajectory-pre-generation (dynamic)"

            metrics.control_latency = duration
            metrics_list.append(metrics)

            child = {
                "prompt": branch_prompt,
                "audio": audio,
                "children": [],
                "modifier": modifier,
                "dimension": dimension,
                "level": next_level,
                "parent": node,
                "node_id": node_id * len(modifiers) + branch_idx,
            }
            node["children"].append(child)

        print(f"  Extended with {len(modifiers)} [{dimension}] branches")
        return metrics_list

    def select_path(self, tree: Dict, choices: List[int]) -> Tuple[np.ndarray, List[str]]:
        """
        Select a path through the tree based on user choices.

        Args:
            tree: Tree structure from generate_branching_tree
            choices: List of branch indices to follow (0-indexed)

        Returns:
            Tuple of (concatenated_audio, list_of_modifiers_taken)
        """
        audio_segments = []
        modifiers_taken = []
        current = tree

        for choice in choices:
            if choice < len(current["children"]):
                current = current["children"][choice]
                if current["audio"] is not None:
                    audio_segments.append(current["audio"])
                if current["modifier"] is not None:
                    modifiers_taken.append(current["modifier"])
            else:
                break

        audio = np.concatenate(audio_segments) if audio_segments else np.array([])
        return audio, modifiers_taken

    def select_path_by_modifiers(self, tree: Dict, modifier_keywords: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Select a path by matching modifier keywords.

        Args:
            tree: Tree structure from generate_branching_tree
            modifier_keywords: Keywords to match at each level (e.g., ["intensifying", "dense"])

        Returns:
            Tuple of (concatenated_audio, list_of_modifiers_taken)
        """
        choices = []
        current = tree

        for keyword in modifier_keywords:
            if not current["children"]:
                break

            # Find best matching child
            best_match = 0
            for i, child in enumerate(current["children"]):
                if child["modifier"] and keyword.lower() in child["modifier"].lower():
                    best_match = i
                    break

            choices.append(best_match)
            current = current["children"][best_match]

        return self.select_path(tree, choices)

    def print_tree(self, tree: Dict, indent: int = 0):
        """Print tree structure for visualization."""
        prefix = "  " * indent

        if tree["modifier"]:
            print(f"{prefix}[{tree['modifier'][:40]}]")
        else:
            print(f"{prefix}ROOT: {tree['prompt'][:40]}...")

        for i, child in enumerate(tree["children"]):
            self.print_tree(child, indent + 1)

    def get_all_paths(self, tree: Dict) -> List[Tuple[List[int], List[str]]]:
        """
        Get all possible paths through the tree.

        Returns:
            List of (choice_indices, modifier_sequence) tuples
        """
        paths = []

        def traverse(node: Dict, path: List[int], modifiers: List[str]):
            if not node["children"]:
                paths.append((path.copy(), modifiers.copy()))
                return

            for i, child in enumerate(node["children"]):
                path.append(i)
                if child["modifier"]:
                    modifiers.append(child["modifier"])
                traverse(child, path, modifiers)
                path.pop()
                if child["modifier"]:
                    modifiers.pop()

        traverse(tree, [], [])
        return paths


def create_trajectory_timeline() -> List[UserEvent]:
    """
    Timeline for Trajectory Pre-Generation Strategy.
    Pre-generated tree with different modifier dimensions per depth.

    With depth=2 and default sequence ["energy", "texture", ...]:
    - Root: "ambient electronic"
    - Depth 1 [energy]: 3 branches (low/medium/high energy)
    - Depth 2 [texture]: 3 branches each (sparse/layered/dense)
    = 1 + 3 + 9 = 13 total buffers

    At leaves, audio loops until user explicitly calls extend_tree.
    select_parent allows going back up to explore different branches.
    """
    return [
        # Build the trajectory tree (setup phase)
        # Each depth level uses a different modifier dimension
        UserEvent(0.0, "build_tree", {
            "prompt": "ambient electronic, evolving",
            "depth": 2,
            "depth_sequence": ["energy", "texture", "mood"],  # Different dimension per level
            "buffer_duration": 5.0
        }),
        # Start at root (instant - tree already built)
        UserEvent(0.0, "play_root", {}),

        # Depth 1: Choose energy level
        UserEvent(5.0, "select_branch", {"modifier": "high energy"}),

        # Depth 2: Choose texture (now at leaf - different dimension!)
        UserEvent(10.0, "select_branch", {"modifier": "dense texture"}),

        # At leaf - loops current audio until we navigate or extend
        # Try select_branch at leaf - stays at current node (loops)
        UserEvent(15.0, "select_branch", {"modifier": "brighter"}),  # No effect - at leaf

        # Go back up to try different texture
        UserEvent(20.0, "select_parent", {}),  # Back to depth 1 (high energy)
        UserEvent(20.0, "select_branch", {"modifier": "sparse texture"}),  # Different texture

        # Go back to root and try different energy
        UserEvent(25.0, "select_parent", {}),  # Back to depth 1
        UserEvent(25.0, "select_parent", {}),  # Back to root
        UserEvent(25.0, "select_branch", {"modifier": "low energy"}),

        # Explore low energy + layered texture
        UserEvent(30.0, "select_branch", {"modifier": "layered"}),
    ]


class TrajectoryStrategySimulator(StrategySimulator):
    """
    Simulator for Trajectory Pre-Generation Strategy.
    Pre-generated tree with different modifier dimensions per depth.
    Bidirectional navigation and explicit extension at leaves.
    """

    def __init__(self, strategy: TrajectoryPreGeneration, buffer_duration: float = 4.0):
        super().__init__(strategy, buffer_duration)
        self.tree: Optional[Dict] = None
        self.current_node: Optional[Dict] = None
        self.path_taken: List[Tuple[str, str]] = []  # (dimension, modifier) pairs

    def pre_generate(self, base_prompt: str, depth: int = 2) -> float:
        """Pre-generate the trajectory tree. Returns generation time."""
        start = time.time()
        self.tree, _ = self.strategy.generate_branching_tree(
            base_prompt, depth=depth, buffer_duration=self.buffer_duration
        )
        self.current_node = self.tree
        return time.time() - start

    def handle_event(self, event: UserEvent, generation_time_override: Optional[float] = None) -> Tuple[Optional[float], str]:
        if event.action == "play_root":
            if self.tree is None:
                return None, "ERROR: Tree not pre-generated"
            self.current_node = self.tree
            self.path_taken = []
            return None, "Playing root node (instant - pre-generated)"

        elif event.action == "select_parent":
            # Bidirectional navigation - go back up the tree
            if self.current_node is None:
                return None, "ERROR: No current node"
            parent = self.current_node.get("parent")
            if parent is None:
                return None, "Already at root - staying here (loops)"
            self.current_node = parent
            if self.path_taken:
                self.path_taken.pop()
            dim = parent.get("dimension", "root")
            return None, f"Moved to parent at depth {parent.get('level', 0)} (instant)"

        elif event.action == "extend_tree":
            # Explicitly extend tree at current leaf
            if self.current_node is None:
                return None, "ERROR: No current node"

            if self.current_node.get("children"):
                return None, "Not at leaf - already has children"

            # Get the dimension for the next level
            next_level = self.current_node.get("level", 0) + 1
            next_dim = self.strategy.get_dimension_for_depth(next_level)
            num_branches = len(self.strategy.MODIFIER_PRESETS.get(next_dim, []))

            if generation_time_override:
                gen_time = generation_time_override * num_branches
            else:
                start = time.time()
                self.strategy.extend_node(
                    self.current_node,
                    duration=self.buffer_duration
                )
                gen_time = time.time() - start

            # Select branch if modifier provided
            modifier = event.payload.get("modifier", "") if isinstance(event.payload, dict) else ""
            children = self.current_node.get("children", [])

            if children:
                selected = None
                if modifier:
                    for child in children:
                        if modifier.lower() in (child.get("modifier") or "").lower():
                            selected = child
                            break
                if selected is None:
                    selected = children[0]

                self.current_node = selected
                self.path_taken.append((next_dim, selected.get("modifier", "")))
                return gen_time, f"Extended tree [{next_dim}] and selected: {selected.get('modifier', '')[:30]}..."

            return gen_time, "Extended tree but no children generated"

        elif event.action == "select_branch":
            if self.current_node is None:
                return None, "ERROR: No current node"

            modifier = event.payload.get("modifier", "") if isinstance(event.payload, dict) else ""
            children = self.current_node.get("children", [])

            # At a leaf - DON'T auto-extend, just stay here (will loop)
            if not children:
                return None, f"At leaf - no children (use extend_tree to go deeper, or loops)"

            # Find matching branch among existing children
            for child in children:
                if modifier.lower() in (child.get("modifier") or "").lower():
                    self.current_node = child
                    dim = child.get("dimension", "")
                    self.path_taken.append((dim, modifier))
                    return None, f"Switched to [{dim}] {modifier[:30]}... (instant)"

            # Default to first branch if no match
            first_child = children[0]
            self.current_node = first_child
            dim = first_child.get("dimension", "")
            self.path_taken.append((dim, first_child.get("modifier", "")))
            return None, f"No match for '{modifier}', defaulted to [{dim}] first branch (instant)"

        return None, f"Unknown action: {event.action}"

    def get_playback_behavior(self) -> str:
        return "looping at leaves, bidirectional tree navigation"
