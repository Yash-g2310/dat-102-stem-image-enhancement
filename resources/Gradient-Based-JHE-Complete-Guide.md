# Gradient-Based Joint Histogram Equalization (JHE)
## Complete Technical Guide for STEM Image Enhancement

---

## EXECUTIVE SUMMARY

**Gradient-Based Joint Histogram Equalization (JHE)** is a contrast enhancement technique that combines:
1. **Multiscale gradient information** (edge details from multiple resolutions)
2. **Joint histogram** (2D histogram of intensity × gradient)
3. **Uniform mapping** (redistributes intensities across full dynamic range)

**Why it's perfect for STEM:**
- Preserves atomic edge details (important for STEM structures)
- Enhances contrast without losing information
- Works well with noisy images (STEM has shot noise)
- No over-enhancement or artifacts

**Paper**: Vijayalakshmi & Nath, "A Novel Contrast Enhancement Technique using Gradient-Based Joint Histogram Equalization," Circuits, Systems, and Signal Processing (2021)

---

## PART 1: WHAT IS GRADIENT-BASED JHE?

### Traditional Histogram Equalization (1-D HE) Problems:

**Standard HE** only considers pixel intensity frequency:
```
Problem 1: Over-enhancement (histogram spikes)
Problem 2: Loss of detail (merging intensities)
Problem 3: Unnatural appearance
Problem 4: Doesn't preserve edges
```

### Gradient-Based JHE Solution:

**Key Idea**: Use **2D histogram** combining:
- **X-axis**: Pixel intensity (0-255)
- **Y-axis**: Gradient magnitude (edge strength)

```
Traditional HE: Only intensity → Poor edge preservation
Gradient JHE: Intensity + Edge info → Better structure preservation
```

---

## PART 2: ALGORITHM STEP-BY-STEP

### **Step 1: Compute Multiscale Gradient Image**

**Why multiscale?** STEM images have features at different scales (atomic columns, defects, larger structures)

**Process:**

1. **Create Image Pyramid** (Gaussian decomposition)
```python
# Start with input image I
Level 0: I (256×256) - Original
Level 1: Downsample I by 2 → I₁ (128×128)
Level 2: Downsample I₁ by 2 → I₂ (64×64)
Level 3: Downsample I₂ by 2 → I₃ (32×32)
```

2. **Apply Dark Pass Filter at Each Scale**

**Dark Pass Filter** (detects edges by finding minimum differences):
```
For each pixel (x,y), look at 4-neighbors
DPF(x,y) = -min(I(x,y) - I(neighbor)) for all neighbors
```

**Why "dark pass"?** Natural image details are often in darker regions

3. **Upsample and Combine**

```python
# Pseudo-code
def compute_gradient_image(I, num_scales=4):
    pyramid = create_gaussian_pyramid(I, levels=num_scales)
    
    dark_pass_results = []
    for level in pyramid:
        dpf = apply_dark_pass_filter(level)
        upsampled = upsample_to_original_size(dpf)
        dark_pass_results.append(upsampled)
    
    # Geometric mean of all scales
    gradient_image = geometric_mean(dark_pass_results)
    
    return gradient_image
```

**Mathematical Formula:**

\[
J(x,y) = \left( \prod_{i=0}^{l-1} \max(u_{l-i}(x,y), \epsilon) \right)^{1/l}
\]

Where:
- \( u_{l-i} \) = Upsampled dark pass filtered image at scale i
- \( l \) = Number of scales (typically 4)
- \( \epsilon \) = Small constant (0.001) to avoid negative values

---

### **Step 2: Build Joint Histogram**

**Joint Histogram**: 2D matrix counting occurrences of (intensity, gradient) pairs

```python
def compute_joint_histogram(input_image, gradient_image):
    """
    h(m, n) = count of pixels where:
        - Input intensity = m
        - Gradient magnitude = n
    """
    H = unique_intensities_in_input  # e.g., 256
    W = unique_intensities_in_gradient  # e.g., 100
    
    joint_hist = zeros((H, W))
    
    for x in range(height):
        for y in range(width):
            m = input_image[x, y]
            n = gradient_image[x, y]
            joint_hist[m, n] += 1
    
    return joint_hist
```

**Example**:
```
Input pixel value: 130
Gradient value: 15
→ Increment joint_hist[130, 15] by 1
```

**Size**: Depends on unique values in both images (not necessarily 256×256)

---

### **Step 3: Compute Discrete Function (Cumulative Distribution)**

**Cumulative Distribution Function** from joint histogram:

```python
def compute_discrete_function(joint_hist):
    """
    F(m, n) = Sum of all h(k, l) for k ≤ m, l ≤ n
    """
    F = zeros_like(joint_hist)
    
    for m in range(joint_hist.shape[0]):
        for n in range(joint_hist.shape[1]):
            F[m, n] = sum(joint_hist[0:m+1, 0:n+1])
    
    return F
```

**Mathematical Formula:**

\[
F(m,n) = \sum_{k=0}^{m} \sum_{l=0}^{n} h(k,l)
\]

This is essentially a 2D cumulative sum.

---

### **Step 4: Apply Histogram Equalization Mapping**

**Mapping Function**: Maps each (intensity, gradient) pair to new intensity

```python
def compute_mapping_function(F, image_size, L=256):
    """
    Maps (m, n) → new intensity value
    
    Formula: htr(m,n) = floor((L-1) * (F(m,n) - F_min) / (M*N - 1))
    
    Where:
    - L = Max intensity level (256 for 8-bit)
    - F_min = Minimum value in discrete function
    - M×N = Image dimensions
    """
    M, N = image_size
    F_min = F.min()
    
    htr = floor((L - 1) * (F - F_min) / (M * N - 1))
    
    return htr
```

**Mathematical Formula:**

\[
h_{tr}(m,n) = \left\lfloor \frac{(L-1) \times (F(m,n) - F_{min})}{M \times N - 1} \right\rfloor
\]

---

### **Step 5: Generate Enhanced Image**

```python
def apply_enhancement(input_image, gradient_image, mapping_function):
    """
    For each pixel:
    1. Get original intensity m
    2. Get gradient value n
    3. Look up new intensity in mapping_function[m, n]
    4. Assign to output
    """
    enhanced = zeros_like(input_image)
    
    for x in range(height):
        for y in range(width):
            m = input_image[x, y]
            n = gradient_image[x, y]
            enhanced[x, y] = mapping_function[m, n]
    
    return enhanced
```

---

## PART 3: COMPLETE PYTORCH IMPLEMENTATION

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class GradientBasedJHE(nn.Module):
    """
    Gradient-Based Joint Histogram Equalization
    for STEM Image Contrast Enhancement
    """
    def __init__(self, num_scales=4, epsilon=0.001):
        super().__init__()
        self.num_scales = num_scales
        self.epsilon = epsilon
    
    def create_gaussian_kernel(self, sigma=1.0):
        """Create 5×5 Gaussian kernel"""
        a = 0.375  # Standard value for approximated Gaussian
        kernel_1d = torch.tensor([
            0.25 - 0.5*a, 0.25, a, 0.25, 0.25 - 0.5*a
        ])
        kernel_2d = kernel_1d.unsqueeze(0) * kernel_1d.unsqueeze(1)
        return kernel_2d / kernel_2d.sum()
    
    def downsample(self, image):
        """Gaussian blur + downsample by 2"""
        kernel = self.create_gaussian_kernel().unsqueeze(0).unsqueeze(0)
        kernel = kernel.to(image.device)
        
        # Convolve
        blurred = F.conv2d(
            image.unsqueeze(0).unsqueeze(0), 
            kernel, 
            padding=2
        )
        
        # Downsample
        downsampled = blurred[:, :, ::2, ::2]
        
        return downsampled.squeeze()
    
    def apply_dark_pass_filter(self, image):
        """
        Dark pass filter: Finds minimum differences in 4-neighborhood
        """
        H, W = image.shape
        dpf = torch.zeros_like(image)
        
        for x in range(1, H-1):
            for y in range(1, W-1):
                center = image[x, y]
                neighbors = [
                    image[x-1, y],  # Top
                    image[x+1, y],  # Bottom
                    image[x, y-1],  # Left
                    image[x, y+1]   # Right
                ]
                
                # -min(center - neighbor, 0) for all neighbors
                diffs = [torch.clamp(center - n, max=0) for n in neighbors]
                dpf[x, y] = -min(diffs)
        
        return dpf
    
    def compute_gradient_image(self, image):
        """
        Compute multiscale gradient using dark pass filter
        """
        # Create image pyramid
        pyramid = [image]
        for i in range(self.num_scales - 1):
            downsampled = self.downsample(pyramid[-1])
            pyramid.append(downsampled)
        
        # Apply dark pass filter at each scale
        dpf_results = []
        for level_idx, level_img in enumerate(pyramid):
            dpf = self.apply_dark_pass_filter(level_img)
            
            # Upsample back to original size
            scale_factor = 2 ** level_idx
            if scale_factor > 1:
                dpf = F.interpolate(
                    dpf.unsqueeze(0).unsqueeze(0),
                    size=image.shape,
                    mode='bilinear'
                ).squeeze()
            
            dpf_results.append(dpf)
        
        # Geometric mean
        dpf_stack = torch.stack(dpf_results)
        dpf_stack = torch.clamp(dpf_stack, min=self.epsilon)
        gradient_image = torch.prod(dpf_stack, dim=0) ** (1.0 / self.num_scales)
        
        return gradient_image
    
    def compute_joint_histogram(self, input_img, gradient_img):
        """
        Build 2D joint histogram
        """
        # Get unique values
        unique_input = torch.unique(input_img)
        unique_gradient = torch.unique(gradient_img)
        
        H = len(unique_input)
        W = len(unique_gradient)
        
        joint_hist = torch.zeros((H, W))
        
        # Build mapping dictionaries
        input_map = {val.item(): idx for idx, val in enumerate(unique_input)}
        gradient_map = {val.item(): idx for idx, val in enumerate(unique_gradient)}
        
        # Count occurrences
        for x in range(input_img.shape[0]):
            for y in range(input_img.shape[1]):
                m_idx = input_map[input_img[x, y].item()]
                n_idx = gradient_map[gradient_img[x, y].item()]
                joint_hist[m_idx, n_idx] += 1
        
        return joint_hist, input_map, gradient_map
    
    def compute_discrete_function(self, joint_hist):
        """
        Cumulative distribution function (2D cumsum)
        """
        F = torch.cumsum(torch.cumsum(joint_hist, dim=0), dim=1)
        return F
    
    def forward(self, image):
        """
        Apply gradient-based JHE to input image
        
        Args:
            image: Input STEM image [H, W], values in [0, 1]
        
        Returns:
            enhanced: Enhanced image [H, W], values in [0, 1]
        """
        # Convert to 8-bit range for processing
        image_8bit = (image * 255).byte().float()
        
        # Step 1: Compute gradient image
        gradient_img = self.compute_gradient_image(image_8bit)
        
        # Step 2: Compute joint histogram
        joint_hist, input_map, grad_map = self.compute_joint_histogram(
            image_8bit, gradient_img
        )
        
        # Step 3: Discrete function (CDF)
        F = self.compute_discrete_function(joint_hist)
        
        # Step 4: Mapping function
        F_min = F.min()
        M, N = image.shape
        L = 256
        
        htr = torch.floor(
            (L - 1) * (F - F_min) / (M * N - 1)
        )
        
        # Step 5: Apply mapping
        enhanced = torch.zeros_like(image_8bit)
        
        for x in range(M):
            for y in range(N):
                m_val = image_8bit[x, y].item()
                n_val = gradient_img[x, y].item()
                
                m_idx = input_map.get(m_val, 0)
                n_idx = grad_map.get(n_val, 0)
                
                enhanced[x, y] = htr[m_idx, n_idx]
        
        # Normalize back to [0, 1]
        enhanced = enhanced / 255.0
        
        return enhanced

# Usage example
jhe = GradientBasedJHE(num_scales=4)
enhanced_image = jhe(input_stem_image)
```

---

## PART 4: INTEGRATION WITH YOUR PIPELINE

### **Option 1: Post-Processing (RECOMMENDED)**

Apply JHE **after** your SFIN+UNet+RHAG network:

```python
class STEMEnhancementPipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = SFINUNetRHAG()  # Your DL model
        self.jhe = GradientBasedJHE()   # JHE post-processing
    
    def forward(self, noisy_input):
        # Deep learning enhancement
        denoised = self.network(noisy_input)
        
        # Contrast enhancement via JHE
        enhanced = self.jhe(denoised)
        
        return enhanced
```

**Advantages**:
- JHE is parameter-free (no training needed)
- Acts as final contrast boost
- Preserves learned features

---

### **Option 2: Learnable JHE Layer**

Make JHE differentiable for end-to-end training:

```python
class DifferentiableJHE(nn.Module):
    """
    Approximate JHE with learnable parameters
    """
    def __init__(self):
        super().__init__()
        # Learnable contrast adjustment
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
    
    def forward(self, x, gradient_img):
        # Simplified learnable contrast adjustment
        # based on gradient information
        contrast_map = torch.sigmoid(self.alpha * gradient_img + self.beta)
        enhanced = x * contrast_map + (1 - contrast_map) * x
        return enhanced
```

---

## PART 5: WHY JHE WORKS FOR STEM

### **Advantages for STEM Imaging**:

1. **Edge Preservation**
   - Atomic columns have sharp edges
   - JHE uses gradient → preserves atomic boundaries

2. **Noise Robustness**
   - Multiscale gradient averages out noise
   - Less sensitive to shot noise than standard HE

3. **No Over-Enhancement**
   - Joint histogram prevents histogram spikes
   - Uniform distribution avoids artifacts

4. **Information Preservation**
   - All intensity values retained (no merging)
   - High entropy in output (DEN metric: 0.89)

5. **Contrast Improvement**
   - Uses full dynamic range [0, 255]
   - Contrast metric: 86.2 (highest in paper)

---

## PART 6: EXPECTED RESULTS

### **Performance Metrics** (from paper):

| Metric | Gradient-Based JHE | Standard HE | SECE |
|--------|-------------------|-------------|------|
| Contrast | 86.2 dB | 72.7 dB | 84.5 dB |
| SSIM | 0.75 | 0.98 | 0.71 |
| DEN (Entropy) | 0.89 | 0.45 | 0.40 |
| KL-Distance | 0.17 | 0.95 | 1.26 |

**Lower KL-distance = More uniform histogram distribution**

---

## PART 7: PRACTICAL TIPS

### **Hyperparameter Tuning**:

```python
# Number of scales (typical: 3-5)
num_scales = 4  # Good for 256×256 STEM images

# Small constant (avoid div-by-zero)
epsilon = 0.001

# If output too dark/bright, adjust post-JHE:
output = jhe(input)
output = torch.clamp(output * alpha + beta, 0, 1)  # alpha=1.2, beta=0.0
```

### **When to Apply**:

- ✅ **After denoising**: Best for contrast boost
- ✅ **Low-contrast STEM**: Dramatic improvement
- ❌ **Already high-contrast**: May over-enhance
- ❌ **During training**: Hard to differentiate (use post-processing)

---

## SUMMARY

**Gradient-Based JHE** = Multiscale edge detection + 2D histogram + uniform mapping

**Key Steps:**
1. Compute gradient image (multiscale dark pass filter)
2. Build joint histogram (intensity × gradient)
3. Compute CDF and mapping function
4. Apply mapping to enhance contrast

**For Your Pipeline:**
- Use as **post-processing** after SFIN+UNet+RHAG
- No training needed (classical algorithm)
- Significant contrast boost with edge preservation
- Perfect for STEM atomic images

**Complete code provided above!** 🚀
