# Real-Time Audio Generation for Live Performance: MusicGen Implementation
Demonstrates the two core problems facing neural audio generation in live performance contexts, along with all proposed mitigation strategies.

## Overview

This implementation uses Meta's **MusicGen** model to demonstrate:

**Problem 1: Buffer-Quantised Input Control**
- Audio generated in discrete buffers (typically 5-30 seconds)
- Parameters can only update at buffer boundaries
- Control latency = buffer duration (orders of magnitude above perceptual thresholds)

**Problem 2: Non-Real-Time Generation**
- Many models generate slower than real-time (Rg < 1.0)
- Cannot sustain continuous playback without buffering strategies

## Installation

```bash
# Install dependencies
pip install transformers torch scipy numpy
```

## Quick Start

### Run All Mitigation Strategies

```bash
python musicgen_realtime_strategies.py --strategy all
```

This runs all strategies from the paper and generates:
- Audio files for each strategy
- Performance metrics comparison table
- Analysis of which problems each strategy addresses

### Run Individual Strategies

```bash
# Section IV-A: Pre-Buffering
python musicgen_realtime_strategies.py --strategy prebuffer

# Section IV-B: Loop-Based Generation
python musicgen_realtime_strategies.py --strategy loop

# Section IV-C: Trajectory Pre-Generation
python musicgen_realtime_strategies.py --strategy trajectory

# Section V-A: Overlapping Streaming
python musicgen_realtime_strategies.py --strategy streaming

# Section V-B: Crossfading Between Parameter States
python musicgen_realtime_strategies.py --strategy crossfade

# Section VI-A: Parameter Space Interpolation
python musicgen_realtime_strategies.py --strategy param-interp

# Section VI-B: Granular-Hybrid Synthesis
python musicgen_realtime_strategies.py --strategy granular
```

## Model Selection

```bash
# Fast, lower quality (300M parameters) - good for testing
python musicgen_realtime_strategies.py --model facebook/musicgen-small

# Balanced (1.5B parameters)
python musicgen_realtime_strategies.py --model facebook/musicgen-medium

# Slow, highest quality (3.3B parameters) - demonstrates Problem 2 clearly
python musicgen_realtime_strategies.py --model facebook/musicgen-large
```

