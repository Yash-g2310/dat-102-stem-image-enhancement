# STEMEnhancementNet: Complete Architecture (Task 1 & 2)

---

## Overview

**STEMEnhancementNet** is a U-Net-inspired architecture designed for STEM image enhancement, used in both Task 1 (Super-Resolution) and Task 2 (Segmentation Enhancement). It combines spatial-frequency interactive blocks (SFIN), a Residual Hybrid Attention Group (RHAG) bottleneck, and Attention Gates for skip connections. The model supports multi-stage outputs for advanced loss functions.

---

## High-Level Structure

- **Input:** 1 channel (grayscale STEM image), 256×256
- **Encoder:** 4 levels, each with SFIN blocks
- **Bottleneck:** RHAG (stack of Hybrid Attention Blocks)
- **Decoder:** 4 levels, each with SFIN blocks and Attention Gates
- **Output:** 1 channel (enhanced image), 256×256
- **Multi-stage outputs:** Bottleneck, decoder, and final output projections

---

## Detailed Architecture

### 1. Input Projection
- `Conv2d(1, base_channels, 3x3, padding=1)`

### 2. Encoder (4 Levels)
Each level:
- **SFINBlock** (see below for details)
- Downsampling: `Conv2d` with stride=2

| Level | Input Size | Channels | SFIN Blocks | Downsample To |
|-------|------------|----------|-------------|---------------|
| 1     | 256×256    | 64       | 2           | 128×128 (128) |
| 2     | 128×128    | 128      | 2           | 64×64 (256)   |
| 3     | 64×64      | 256      | 2           | 32×32 (512)   |
| 4     | 32×32      | 512      | 2           | 16×16 (512)   |

### 3. Bottleneck (RHAG)
- **RHAG**: Residual Hybrid Attention Group
  - Channels: 512
  - Number of HAB blocks: 2 (Task 2) or 3 (Task 1, default)
  - Each HAB block:
    - Window-based multi-head self-attention (window size=8, 8 heads)
    - Channel Attention Block (CAB)
    - MLP (expansion ratio 4)
  - Residual connection with 3×3 conv

### 4. Decoder (4 Levels)
Each level:
- Upsampling: `ConvTranspose2d`
- **Attention Gate**: Filters encoder features using decoder context
- Concatenate upsampled + gated encoder features
- **SFINBlock** (see below)

| Level | Input Size | Channels | SFIN Blocks | Skip Connection |
|-------|------------|----------|-------------|-----------------|
| 1     | 16×16→32×32| 512      | 2           | Encoder 4       |
| 2     | 32×32→64×64| 256      | 2           | Encoder 3       |
| 3     | 64×64→128×128| 128    | 2           | Encoder 2       |
| 4     |128×128→256×256| 64    | 2           | Encoder 1       |

### 5. Output Projection
- `Conv2d(64, 1, 3x3, padding=1)`

### 6. Multi-Stage Supervision
- Bottleneck projection: `Conv2d(512, 1, 1x1)`
- Decoder projection: `Conv2d(64, 1, 1x1)`

---

## SFINBlock (Spatial-Frequency Interactive Network)
- **Input projection:** `Conv2d(in_channels, out_channels, 3x3, padding=1)`
- **Stacked SFINResBlocks:** (default: 2 per block)
  - Each SFINResBlock:
    - Splits features into local (spatial) and global (frequency) branches
    - Local: standard convs
    - Global: Fast Fourier Convolution (FFC) + SpectralTransform (FourierUnit)
    - Residual connection
- **Output projection:** `Conv2d(out_channels, out_channels, 3x3, padding=1)`

---

## RHAG (Residual Hybrid Attention Group)
- **Stack of HAB blocks:** (2 or 3 blocks)
  - Each HAB block:
    - Window-based multi-head self-attention (window size=8, 8 heads)
    - Channel Attention Block (CAB)
    - MLP (expansion ratio 4)
    - Residual connections
- **Final residual:** 3×3 conv + skip connection

---

## Attention Gate (per skip connection)
- Filters encoder features using decoder context
- 1×1 convs + batch norm + sigmoid
- Output: attention-weighted encoder features

---

## Channel Dimensions (for base_channels=64)
| Level | Encoder | Decoder |
|-------|---------|---------|
| 1     | 64      | 64      |
| 2     | 128     | 128     |
| 3     | 256     | 256     |
| 4     | 512     | 512     |

---

## Summary Table
| Stage      | Block Type         | Channels | Blocks | Notes                       |
|------------|--------------------|----------|--------|-----------------------------|
| Input      | Conv2d             | 1→64     | 1      |                             |
| Encoder 1  | SFINBlock          | 64       | 2      |                             |
| Encoder 2  | SFINBlock          | 128      | 2      |                             |
| Encoder 3  | SFINBlock          | 256      | 2      |                             |
| Encoder 4  | SFINBlock          | 512      | 2      |                             |
| Bottleneck | RHAG               | 512      | 2 or 3 | Each: 1 HAB (8 heads, win8) |
| Decoder 1  | SFINBlock+AG       | 512      | 2      | AG: 512, skip: 512          |
| Decoder 2  | SFINBlock+AG       | 256      | 2      | AG: 256, skip: 256          |
| Decoder 3  | SFINBlock+AG       | 128      | 2      | AG: 128, skip: 128          |
| Decoder 4  | SFINBlock+AG       | 64       | 2      | AG: 64, skip: 64            |
| Output     | Conv2d             | 64→1     | 1      |                             |

---

## Notes
- **SFIN blocks per encoder/decoder level:** 2
- **RHAG blocks in bottleneck:** 2 (Task 2) or 3 (Task 1, default)
- **Attention Gates:** Used at every skip connection
- **Multi-stage outputs:** For advanced loss (bottleneck, decoder, final)
- **All convolutions:** 3×3 unless otherwise noted
- **All upsampling:** ConvTranspose2d (4×4, stride=2, padding=1)

---

## Diagram (Textual)

```
Input (1×256×256)
  │
[Conv2d 1→64]
  │
[SFINBlock×2, 64] ──────────────┐
  │                             │
[Downsample]                    │
  │                             │
[SFINBlock×2, 128] ──────────┐  │
  │                         │  │
[Downsample]                │  │
  │                         │  │
[SFINBlock×2, 256] ──────┐  │  │
  │                     │  │  │
[Downsample]            │  │  │
  │                     │  │  │
[SFINBlock×2, 512] ──┐  │  │  │
  │                 │  │  │  │
[Downsample]        │  │  │  │
  │                 │  │  │  │
[RHAG×2/3, 512]     │  │  │  │
  │                 │  │  │  │
[Up]                │  │  │  │
  │                 │  │  │  │
[AG+Concat]◄────────┘  │  │  │
[SFINBlock×2, 512]     │  │  │
[Up]                   │  │  │
[AG+Concat]◄───────────┘  │  │
[SFINBlock×2, 256]        │  │
[Up]                      │  │
[AG+Concat]◄──────────────┘  │
[SFINBlock×2, 128]           │
[Up]                         │
[AG+Concat]◄─────────────────┘
[SFINBlock×2, 64]
  │
[Conv2d 64→1]
  │
Output (1×256×256)
```

---

## Loss Functions

The model is trained with a composite loss to ensure both pixel-level accuracy and perceptual/structural fidelity:

- **MSE Loss (Mean Squared Error):** Main loss for pixel-wise similarity between output and target.
- **L1 Loss:** (sometimes included) For additional pixel-level robustness.
- **Perceptual Loss:**
  - Uses a pre-trained network (e.g., VGG) to compare high-level features between output and target.
  - Encourages preservation of structural and textural details.
- **Frequency Loss:**
  - Compares the frequency spectra (e.g., via FFT) of output and target images.
  - Ensures the model preserves atomic lattice periodicity and fine details.
- **Multi-Stage Loss:**
  - Supervision is applied not only to the final output, but also to intermediate outputs (bottleneck and decoder projections).
  - This stabilizes training and improves convergence.

### Example Loss Weights (Task 2)

```
MultiStageLoss(
    weights={'final': 0.9, 'perceptual': 0.05, 'frequency': 0.05},
    use_perceptual=True,
    use_frequency=True
)
```

### Loss Formula

$$
	ext{Total Loss} = w_{final} \cdot \text{MSE}_{final} + w_{perceptual} \cdot \text{Perceptual}_{final} + w_{frequency} \cdot \text{Frequency}_{final}
$$

Where $w_{final}$, $w_{perceptual}$, $w_{frequency}$ are the weights for each loss component.

### Notes
- Perceptual and frequency losses are used with small weights for stability and structure.
- Multi-stage supervision (bottleneck, decoder, final) helps prevent vanishing gradients and improves early training.
- All losses are computed on normalized images (range [0, 1]).

---

**This architecture is used in both Task 1 and Task 2, with only minor differences in the number of RHAG blocks in the bottleneck.**
