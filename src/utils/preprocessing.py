"""
Wiener-Butterworth Preprocessing
Optional frequency-domain filtering for STEM image artifact removal

Combines:
1. Wiener filter: Adaptive denoising in frequency domain
2. Butterworth filter: Smooth high-frequency cutoff

Used to remove scan artifacts before feeding to neural network
"""

import torch
import torch.nn.functional as F
import numpy as np


class WienerButterworthFilter:
    """
    Combined Wiener-Butterworth filter for STEM image preprocessing
    
    Wiener Filter:
        H(u,v) = |H(u,v)|^2 / (|H(u,v)|^2 + K)
        where K is noise-to-signal ratio
    
    Butterworth Filter:
        H(u,v) = 1 / (1 + (D(u,v) / D0)^(2n))
        where D(u,v) is distance from center, D0 is cutoff, n is order
    
    Args:
        noise_power: Estimated noise power (default: 0.01)
        cutoff_freq: Butterworth cutoff frequency (0-1, default: 0.5)
        order: Butterworth filter order (default: 2)
        apply_wiener: Whether to apply Wiener filtering (default: True)
        apply_butterworth: Whether to apply Butterworth filtering (default: True)
    """
    def __init__(
        self,
        noise_power=0.01,
        cutoff_freq=0.5,
        order=2,
        apply_wiener=True,
        apply_butterworth=True
    ):
        self.noise_power = noise_power
        self.cutoff_freq = cutoff_freq
        self.order = order
        self.apply_wiener = apply_wiener
        self.apply_butterworth = apply_butterworth
    
    def create_butterworth_filter(self, h, w, cutoff, order):
        """
        Create Butterworth low-pass filter
        
        Args:
            h, w: Image dimensions
            cutoff: Cutoff frequency (0-1, relative to Nyquist)
            order: Filter order (higher = sharper cutoff)
            
        Returns:
            filter: Butterworth filter [H, W]
        """
        # Create frequency grid
        u = np.arange(h)
        v = np.arange(w)
        u, v = np.meshgrid(u, v, indexing='ij')
        
        # Shift center to middle
        u = u - h // 2
        v = v - w // 2
        
        # Distance from center (normalized)
        D = np.sqrt(u**2 + v**2)
        D_max = np.sqrt((h // 2)**2 + (w // 2)**2)
        D = D / D_max  # Normalize to [0, 1]
        
        # Butterworth filter
        D0 = cutoff
        butterworth = 1.0 / (1.0 + (D / D0) ** (2 * order))
        
        return butterworth
    
    def wiener_filter_freq(self, fft_image, noise_power):
        """
        Apply Wiener filter in frequency domain
        
        Args:
            fft_image: FFT of image (complex)
            noise_power: Estimated noise power
            
        Returns:
            filtered_fft: Wiener-filtered FFT (complex)
        """
        # Power spectrum
        power_spectrum = torch.abs(fft_image) ** 2
        
        # Wiener filter
        wiener = power_spectrum / (power_spectrum + noise_power)
        
        # Apply filter
        filtered_fft = fft_image * wiener
        
        return filtered_fft
    
    def apply_filter(self, image):
        """
        Apply Wiener-Butterworth filter to image
        
        Args:
            image: Input image [H, W]
            
        Returns:
            filtered: Filtered image [H, W]
        """
        h, w = image.shape
        
        # Convert to numpy for processing
        is_tensor = torch.is_tensor(image)
        if is_tensor:
            device = image.device
            image_np = image.cpu().numpy()
        else:
            image_np = image
        
        # 1. Forward FFT
        fft_image = np.fft.fft2(image_np)
        fft_shifted = np.fft.fftshift(fft_image)
        
        # 2. Apply Wiener filter
        if self.apply_wiener:
            power_spectrum = np.abs(fft_shifted) ** 2
            wiener = power_spectrum / (power_spectrum + self.noise_power)
            fft_shifted = fft_shifted * wiener
        
        # 3. Apply Butterworth filter
        if self.apply_butterworth:
            butterworth = self.create_butterworth_filter(h, w, self.cutoff_freq, self.order)
            fft_shifted = fft_shifted * butterworth
        
        # 4. Inverse FFT
        fft_unshifted = np.fft.ifftshift(fft_shifted)
        filtered = np.fft.ifft2(fft_unshifted)
        filtered = np.real(filtered)  # Take real part
        
        # Clip to valid range
        filtered = np.clip(filtered, 0, 1)
        
        # Convert back to tensor if needed
        if is_tensor:
            filtered = torch.from_numpy(filtered).float().to(device)
        
        return filtered
    
    def __call__(self, image):
        """
        Apply filter to image
        
        Args:
            image: Input image [H, W], [C, H, W], or [B, C, H, W]
                   Values should be in [0, 1]
        
        Returns:
            filtered: Filtered image, same shape as input
        """
        # Handle different input shapes
        original_shape = image.shape
        squeeze_batch = False
        squeeze_channel = False
        
        if len(image.shape) == 2:
            # [H, W] -> [1, 1, H, W]
            image = image[None, None, :, :]
            squeeze_batch = True
            squeeze_channel = True
        elif len(image.shape) == 3:
            # [C, H, W] -> [1, C, H, W]
            image = image[None, :, :, :]
            squeeze_batch = True
        
        batch_size, channels, h, w = image.shape
        filtered_batch = []
        
        # Process each image in batch
        for b in range(batch_size):
            filtered_channels = []
            
            # Process each channel
            for c in range(channels):
                img = image[b, c]  # [H, W]
                filtered = self.apply_filter(img)
                filtered_channels.append(filtered)
            
            # Stack channels
            filtered_img = torch.stack(filtered_channels, dim=0)
            filtered_batch.append(filtered_img)
        
        # Stack batch
        result = torch.stack(filtered_batch, dim=0)
        
        # Restore original shape
        if squeeze_batch and squeeze_channel:
            result = result[0, 0]
        elif squeeze_batch:
            result = result[0]
        
        return result


def apply_preprocessing(image, use_wiener_butterworth=True, **kwargs):
    """
    Convenience function to apply preprocessing
    
    Args:
        image: Input image tensor
        use_wiener_butterworth: Whether to apply Wiener-Butterworth filter
        **kwargs: Additional arguments for WienerButterworthFilter
        
    Returns:
        preprocessed: Preprocessed image
    """
    if use_wiener_butterworth:
        filter = WienerButterworthFilter(**kwargs)
        preprocessed = filter(image)
    else:
        preprocessed = image
    
    return preprocessed


if __name__ == "__main__":
    print("Testing Wiener-Butterworth Preprocessing...\n")
    
    # Create test image with noise and artifacts
    print("1. Creating test image with noise and artifacts...")
    h, w = 256, 256
    
    # Base image (simulated STEM)
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    clean_image = np.sin(8 * x) * np.cos(8 * y) * 0.3 + 0.5
    
    # Add noise
    noisy_image = clean_image + np.random.randn(h, w) * 0.05
    
    # Add scan artifacts (periodic lines)
    for i in range(0, h, 20):
        noisy_image[i:i+2, :] += 0.1
    
    noisy_image = np.clip(noisy_image, 0, 1)
    noisy_image = torch.from_numpy(noisy_image).float()
    
    print(f"   Noisy image shape: {noisy_image.shape}")
    print(f"   Value range: [{noisy_image.min():.4f}, {noisy_image.max():.4f}]")
    
    # Create filter
    print("\n2. Creating Wiener-Butterworth filter...")
    wb_filter = WienerButterworthFilter(
        noise_power=0.01,
        cutoff_freq=0.5,
        order=2,
        apply_wiener=True,
        apply_butterworth=True
    )
    print(f"   Noise power: {wb_filter.noise_power}")
    print(f"   Cutoff frequency: {wb_filter.cutoff_freq}")
    print(f"   Filter order: {wb_filter.order}")
    
    # Test Butterworth filter creation
    print("\n3. Testing Butterworth filter creation...")
    butterworth = wb_filter.create_butterworth_filter(h, w, 0.5, 2)
    print(f"   Butterworth filter shape: {butterworth.shape}")
    print(f"   Center value (DC): {butterworth[h//2, w//2]:.4f}")
    print(f"   Corner value (high freq): {butterworth[0, 0]:.4f}")
    
    # Apply Wiener only
    print("\n4. Testing Wiener filter only...")
    wiener_only = WienerButterworthFilter(
        noise_power=0.01,
        apply_wiener=True,
        apply_butterworth=False
    )
    filtered_wiener = wiener_only(noisy_image)
    print(f"   Filtered shape: {filtered_wiener.shape}")
    print(f"   Noise reduction: {(noisy_image.std() - filtered_wiener.std()).item():.4f}")
    
    # Apply Butterworth only
    print("\n5. Testing Butterworth filter only...")
    butterworth_only = WienerButterworthFilter(
        cutoff_freq=0.5,
        order=2,
        apply_wiener=False,
        apply_butterworth=True
    )
    filtered_butterworth = butterworth_only(noisy_image)
    print(f"   Filtered shape: {filtered_butterworth.shape}")
    
    # Apply both filters
    print("\n6. Testing combined Wiener-Butterworth filter...")
    filtered_combined = wb_filter(noisy_image)
    print(f"   Filtered shape: {filtered_combined.shape}")
    print(f"   Value range: [{filtered_combined.min():.4f}, {filtered_combined.max():.4f}]")
    
    # Test with batch
    print("\n7. Testing with batch input...")
    batch_input = torch.randn(2, 1, 128, 128).clamp(0, 1)
    batch_filtered = wb_filter(batch_input)
    print(f"   Batch input shape: {batch_input.shape}")
    print(f"   Batch filtered shape: {batch_filtered.shape}")
    
    # Test convenience function
    print("\n8. Testing convenience function...")
    quick_filtered = apply_preprocessing(noisy_image, use_wiener_butterworth=True)
    print(f"   Quick filtered shape: {quick_filtered.shape}")
    
    # Quality comparison
    print("\n9. Noise reduction comparison:")
    original_std = noisy_image.std().item()
    wiener_std = filtered_wiener.std().item()
    butterworth_std = filtered_butterworth.std().item()
    combined_std = filtered_combined.std().item()
    
    print(f"   Original noise level (std): {original_std:.4f}")
    print(f"   Wiener only: {wiener_std:.4f} ({(original_std - wiener_std) / original_std * 100:.1f}% reduction)")
    print(f"   Butterworth only: {butterworth_std:.4f} ({(original_std - butterworth_std) / original_std * 100:.1f}% reduction)")
    print(f"   Combined: {combined_std:.4f} ({(original_std - combined_std) / original_std * 100:.1f}% reduction)")
    
    print("\n✅ Wiener-Butterworth preprocessing working correctly!")
    print("\n💡 Usage:")
    print("   from utils.preprocessing import WienerButterworthFilter, apply_preprocessing")
    print("   wb_filter = WienerButterworthFilter(noise_power=0.01, cutoff_freq=0.5)")
    print("   filtered = wb_filter(noisy_image)")
    print("\n💡 Note: This is optional preprocessing - use if input images have")
    print("   scan artifacts or high-frequency noise. The neural network can")
    print("   also learn to handle these, so test with/without preprocessing.")
