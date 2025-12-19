# STEMEnhancementNet: Architecture, Attention, Skip Connections, and JHE

---

## 1. Model Architecture (Summary)

- **Type:** U-Net variant for STEM image enhancement
- **Encoder:** 4 levels, each with 2 SFIN blocks
- **Bottleneck:** RHAG (Residual Hybrid Attention Group, 2 or 3 HAB blocks)
- **Decoder:** 4 levels, each with 2 SFIN blocks and Attention Gates
- **Skip Connections:** Between encoder and decoder at each level, filtered by Attention Gates
- **Multi-stage outputs:** Bottleneck, decoder, and final output projections

---

## 2. Gated Attention (RHAG)

- **RHAG (Residual Hybrid Attention Group):**
  - Stack of HAB (Hybrid Attention Block) modules
  - Each HAB block:
    - **Window-based Multi-head Self-Attention** (local windows, 8 heads, window size=8)
    - **Channel Attention Block (CAB):** Squeeze-and-excitation style
    - **MLP:** Feed-forward network (expansion ratio 4)
    - **Residual connections** after each sub-block
  - **Final residual:** 3×3 conv + skip connection

---

## 3. Attention Gates (Skip Connections)

- **AttentionGate:**
  - Used at every skip connection between encoder and decoder
  - Filters encoder features using decoder context (gating signal)
  - Structure:
    - 1×1 convs + batch norm for both encoder and decoder features
    - Combine with ReLU, then 1×1 conv + sigmoid to produce attention map
    - Output: encoder features × attention map (elementwise)
  - **Purpose:**
    - Allows the model to focus on relevant spatial regions in skip connections
    - Reduces irrelevant feature propagation

---

## 4. Skip Connections (Details)

- **Skip connections** are present at all four encoder-decoder levels
- Each skip connection passes encoder features to the decoder, but only after filtering by an Attention Gate
- This is more selective than standard U-Net skip connections

---

## 5. Gradient-Based JHE (Post-Processing)

- **GradientBasedJHE:**
  - Classical image processing post-processing for STEM images
  - Steps:
    1. **Multiscale gradient extraction** (4 scales, dark pass filter)
    2. **2D joint histogram** (intensity × gradient)
    3. **Uniform mapping** for contrast enhancement
  - **Purpose:**
    - Enhances local contrast and atomic features in STEM images
    - Can be applied to model outputs for further improvement
  - **Usage:**
    - `from utils.jhe import GradientBasedJHE, apply_jhe_postprocessing`
    - `enhanced = apply_jhe_postprocessing(model_output)`

---

## 6. Full Model Flow (with Attention, Skip, and JHE)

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
  │
[GradientBasedJHE (optional post-processing)]
  │
Enhanced Output
```

---

## 7. References
- **Gated Attention (RHAG):** Hybrid Attention Transformer (HAT), CVPR 2023
- **Attention Gates:** Attention U-Net, MICCAI 2018
- **Gradient-Based JHE:** Classical STEM image enhancement

---

**This document covers all advanced architectural features: gated attention (RHAG), skip connections with attention, and gradient-based JHE post-processing.**
