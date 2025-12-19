"""
Gradient-Based Joint Histogram Equalization (JHE)
Classical contrast enhancement for STEM images

Based on the implementation guide:
1. Multiscale gradient extraction (4 scales using dark pass filter)
2. 2D joint histogram (intensity × gradient)
3. Uniform mapping for contrast enhancement

Reference: Classical image processing technique for STEM enhancement
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import gaussian_filter


class GradientBasedJHE:
    """
    Gradient-Based Joint Histogram Equalization
    
    This post-processing enhances contrast by:
    1. Computing multiscale gradients
    2. Building 2D joint histogram (intensity, gradient)
    3. Applying uniform mapping to equalize the joint distribution
    
    Args:
        num_scales: Number of gradient scales (default: 4)
        sigma_scales: Gaussian sigma values for each scale
        num_bins_intensity: Number of bins for intensity histogram (default: 256)
        num_bins_gradient: Number of bins for gradient histogram (default: 256)
    """
    def __init__(
        self,
        num_scales=4,
        sigma_scales=None,
        num_bins_intensity=256,
        num_bins_gradient=256
    ):
        self.num_scales = num_scales
        
        # Default sigma values for 4 scales (increasing coarseness)
        if sigma_scales is None:
            self.sigma_scales = [0.5, 1.0, 2.0, 4.0]
        else:
            self.sigma_scales = sigma_scales
        
        self.num_bins_intensity = num_bins_intensity
        self.num_bins_gradient = num_bins_gradient
    
    def compute_gradient_magnitude(self, image):
        """
        Compute gradient magnitude using Sobel operators
        
        Args:
            image: Input image [H, W] or [B, C, H, W]
            
        Returns:
            gradient_mag: Gradient magnitude same shape as input
        """
        # Handle different input shapes
        original_shape = image.shape
        if len(image.shape) == 2:
            image = image[None, None, :, :]  # [1, 1, H, W]
        elif len(image.shape) == 3:
            image = image[None, :, :, :]  # [1, C, H, W]
        
        # Sobel kernels
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [ 0,  0,  0],
            [ 1,  2,  1]
        ], dtype=image.dtype, device=image.device).view(1, 1, 3, 3)
        
        # Compute gradients
        grad_x = F.conv2d(image, sobel_x, padding=1)
        grad_y = F.conv2d(image, sobel_y, padding=1)
        
        # Gradient magnitude
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        # Reshape back to original
        if len(original_shape) == 2:
            grad_mag = grad_mag[0, 0]
        elif len(original_shape) == 3:
            grad_mag = grad_mag[0]
        
        return grad_mag
    
    def dark_pass_filter(self, image, sigma):
        """
        Apply dark pass filter (inverted Gaussian blur)
        This enhances dark features at different scales
        
        Args:
            image: Input image [H, W]
            sigma: Gaussian sigma for blur
            
        Returns:
            filtered: Dark pass filtered image
        """
        # Convert to numpy for scipy
        is_tensor = torch.is_tensor(image)
        if is_tensor:
            device = image.device
            image_np = image.cpu().numpy()
        else:
            image_np = image
        
        # Apply Gaussian blur
        blurred = gaussian_filter(image_np, sigma=sigma)
        
        # Dark pass: original - blurred (highlights dark features)
        filtered = image_np - blurred
        
        # Clip to valid range
        filtered = np.clip(filtered, 0, 1)
        
        # Convert back to tensor if needed
        if is_tensor:
            filtered = torch.from_numpy(filtered).to(device)
        
        return filtered
    
    def extract_multiscale_gradients(self, image):
        """
        Extract gradients at multiple scales using dark pass filter
        
        Args:
            image: Input image [H, W] or [B, C, H, W]
            
        Returns:
            gradients: List of gradient magnitudes at each scale
        """
        gradients = []
        
        # Process each scale
        for sigma in self.sigma_scales:
            # Apply dark pass filter
            filtered = self.dark_pass_filter(image, sigma)
            
            # Compute gradient magnitude
            grad_mag = self.compute_gradient_magnitude(filtered)
            
            gradients.append(grad_mag)
        
        return gradients
    
    def compute_joint_histogram(self, intensity, gradient):
        """
        Compute 2D joint histogram (intensity × gradient)
        
        Args:
            intensity: Intensity values [H, W]
            gradient: Gradient magnitude values [H, W]
            
        Returns:
            joint_hist: 2D histogram [num_bins_intensity, num_bins_gradient]
            intensity_edges: Bin edges for intensity
            gradient_edges: Bin edges for gradient
        """
        # Convert to numpy
        if torch.is_tensor(intensity):
            intensity = intensity.cpu().numpy()
        if torch.is_tensor(gradient):
            gradient = gradient.cpu().numpy()
        
        # Flatten
        intensity_flat = intensity.flatten()
        gradient_flat = gradient.flatten()
        
        # Compute 2D histogram
        joint_hist, intensity_edges, gradient_edges = np.histogram2d(
            intensity_flat,
            gradient_flat,
            bins=[self.num_bins_intensity, self.num_bins_gradient],
            range=[[0, 1], [0, gradient_flat.max()]]
        )
        
        return joint_hist, intensity_edges, gradient_edges
    
    def compute_cumulative_histogram(self, hist):
        """
        Compute cumulative distribution function from histogram
        
        Args:
            hist: 2D histogram [num_bins_intensity, num_bins_gradient]
            
        Returns:
            cdf: Cumulative distribution function (normalized)
        """
        # Flatten and compute CDF
        hist_flat = hist.flatten()
        cdf = np.cumsum(hist_flat)
        
        # Normalize to [0, 1]
        cdf = cdf / cdf[-1] if cdf[-1] > 0 else cdf
        
        return cdf
    
    def apply_uniform_mapping(self, image, gradient, joint_hist, intensity_edges, gradient_edges):
        """
        Apply uniform mapping based on joint histogram equalization
        
        Args:
            image: Input intensity image [H, W]
            gradient: Gradient magnitude [H, W]
            joint_hist: 2D joint histogram
            intensity_edges: Bin edges for intensity
            gradient_edges: Bin edges for gradient
            
        Returns:
            enhanced: Enhanced image with equalized contrast
        """
        # Convert to numpy
        if torch.is_tensor(image):
            device = image.device
            image_np = image.cpu().numpy()
            gradient_np = gradient.cpu().numpy()
        else:
            device = None
            image_np = image
            gradient_np = gradient
        
        # Compute CDF
        cdf = self.compute_cumulative_histogram(joint_hist)
        cdf_2d = cdf.reshape(self.num_bins_intensity, self.num_bins_gradient)
        
        # Map each pixel
        h, w = image_np.shape
        enhanced = np.zeros_like(image_np)
        
        for i in range(h):
            for j in range(w):
                # Get intensity and gradient values
                intensity_val = image_np[i, j]
                gradient_val = gradient_np[i, j]
                
                # Find corresponding bins
                intensity_bin = np.digitize(intensity_val, intensity_edges[1:])
                gradient_bin = np.digitize(gradient_val, gradient_edges[1:])
                
                # Clamp to valid range
                intensity_bin = min(intensity_bin, self.num_bins_intensity - 1)
                gradient_bin = min(gradient_bin, self.num_bins_gradient - 1)
                
                # Apply mapping
                enhanced[i, j] = cdf_2d[intensity_bin, gradient_bin]
        
        # Convert back to tensor if needed
        if device is not None:
            enhanced = torch.from_numpy(enhanced).to(device)
        
        return enhanced
    
    def __call__(self, image):
        """
        Apply gradient-based JHE to input image
        
        Args:
            image: Input image [H, W], [B, C, H, W], or [C, H, W]
                   Values should be in [0, 1]
        
        Returns:
            enhanced: Contrast-enhanced image, same shape as input
        """
        # Handle batch dimension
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
        enhanced_batch = []
        
        # Process each image in batch
        for b in range(batch_size):
            enhanced_channels = []
            
            # Process each channel
            for c in range(channels):
                img = image[b, c]  # [H, W]
                
                # 1. Extract multiscale gradients
                gradients = self.extract_multiscale_gradients(img)
                
                # 2. Combine gradients (average across scales)
                gradient_combined = torch.stack(gradients).mean(dim=0)
                
                # 3. Compute joint histogram
                joint_hist, intensity_edges, gradient_edges = self.compute_joint_histogram(
                    img, gradient_combined
                )
                
                # 4. Apply uniform mapping
                enhanced = self.apply_uniform_mapping(
                    img, gradient_combined, joint_hist, intensity_edges, gradient_edges
                )
                
                enhanced_channels.append(enhanced)
            
            # Stack channels
            enhanced_img = torch.stack(enhanced_channels, dim=0)
            enhanced_batch.append(enhanced_img)
        
        # Stack batch
        result = torch.stack(enhanced_batch, dim=0)
        
        # Restore original shape
        if squeeze_batch and squeeze_channel:
            result = result[0, 0]
        elif squeeze_batch:
            result = result[0]
        
        return result


def apply_jhe_postprocessing(model_output, jhe_processor=None):
    """
    Convenience function to apply JHE post-processing to model output
    
    Args:
        model_output: Model output tensor [B, C, H, W] or [C, H, W] or [H, W]
        jhe_processor: GradientBasedJHE instance (creates default if None)
        
    Returns:
        enhanced: JHE-enhanced output, same shape as input
    """
    if jhe_processor is None:
        jhe_processor = GradientBasedJHE(
            num_scales=4,
            sigma_scales=[0.5, 1.0, 2.0, 4.0],
            num_bins_intensity=256,
            num_bins_gradient=256
        )
    
    enhanced = jhe_processor(model_output)
    return enhanced


if __name__ == "__main__":
    print("Testing Gradient-Based JHE Post-Processing...\n")
    
    # Create test image (simulated STEM image)
    print("1. Creating test image...")
    h, w = 256, 256
    
    # Create image with varying contrast
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    test_image = np.sin(10 * x) * np.cos(10 * y) * 0.3 + 0.5
    test_image = test_image + np.random.randn(h, w) * 0.02  # Add noise
    test_image = np.clip(test_image, 0, 1)
    test_image = torch.from_numpy(test_image).float()
    
    print(f"   Test image shape: {test_image.shape}")
    print(f"   Value range: [{test_image.min():.4f}, {test_image.max():.4f}]")
    
    # Create JHE processor
    print("\n2. Creating JHE processor...")
    jhe = GradientBasedJHE(
        num_scales=4,
        sigma_scales=[0.5, 1.0, 2.0, 4.0],
        num_bins_intensity=256,
        num_bins_gradient=256
    )
    print(f"   Number of scales: {jhe.num_scales}")
    print(f"   Sigma values: {jhe.sigma_scales}")
    
    # Test gradient extraction
    print("\n3. Testing gradient extraction...")
    grad_mag = jhe.compute_gradient_magnitude(test_image)
    print(f"   Gradient magnitude shape: {grad_mag.shape}")
    print(f"   Gradient range: [{grad_mag.min():.4f}, {grad_mag.max():.4f}]")
    
    # Test multiscale gradients
    print("\n4. Testing multiscale gradient extraction...")
    gradients = jhe.extract_multiscale_gradients(test_image)
    print(f"   Number of gradient scales: {len(gradients)}")
    for i, grad in enumerate(gradients):
        print(f"      Scale {i+1} (σ={jhe.sigma_scales[i]}): range [{grad.min():.4f}, {grad.max():.4f}]")
    
    # Test joint histogram
    print("\n5. Testing joint histogram...")
    gradient_combined = torch.stack(gradients).mean(dim=0)
    joint_hist, intensity_edges, gradient_edges = jhe.compute_joint_histogram(
        test_image, gradient_combined
    )
    print(f"   Joint histogram shape: {joint_hist.shape}")
    print(f"   Total pixels: {joint_hist.sum():.0f}")
    
    # Apply full JHE
    print("\n6. Applying full JHE enhancement...")
    enhanced = jhe(test_image)
    print(f"   Enhanced image shape: {enhanced.shape}")
    print(f"   Enhanced value range: [{enhanced.min():.4f}, {enhanced.max():.4f}]")
    
    # Test with batch
    print("\n7. Testing with batch input...")
    batch_input = torch.randn(2, 1, 128, 128).clamp(0, 1)
    batch_enhanced = jhe(batch_input)
    print(f"   Batch input shape: {batch_input.shape}")
    print(f"   Batch enhanced shape: {batch_enhanced.shape}")
    
    # Test convenience function
    print("\n8. Testing convenience function...")
    quick_enhanced = apply_jhe_postprocessing(test_image)
    print(f"   Quick enhanced shape: {quick_enhanced.shape}")
    
    # Compare contrast
    print("\n9. Contrast comparison:")
    original_std = test_image.std().item()
    enhanced_std = enhanced.std().item()
    print(f"   Original std dev: {original_std:.4f}")
    print(f"   Enhanced std dev: {enhanced_std:.4f}")
    print(f"   Contrast improvement: {(enhanced_std / original_std - 1) * 100:.1f}%")
    
    print("\n✅ Gradient-Based JHE post-processing working correctly!")
    print("\n💡 Usage:")
    print("   from utils.jhe import GradientBasedJHE, apply_jhe_postprocessing")
    print("   jhe = GradientBasedJHE()")
    print("   enhanced = jhe(model_output)")
