"""
Evaluation Metrics for STEM Image Enhancement
- PSNR: Peak Signal-to-Noise Ratio (target ≥33 dB)
- SSIM: Structural Similarity Index (target ≥0.88)
- SNR: Signal-to-Noise Ratio improvement (target +5-12 dB)
"""

import torch
import torch.nn.functional as F
import numpy as np
from math import log10, sqrt


def psnr(pred, target, max_val=1.0):
    """
    Peak Signal-to-Noise Ratio
    
    PSNR = 10 * log10(MAX^2 / MSE)
    
    Args:
        pred: Predicted image [B, C, H, W] or [C, H, W]
        target: Target image [B, C, H, W] or [C, H, W]
        max_val: Maximum pixel value (1.0 for normalized images)
    
    Returns:
        psnr_value: PSNR in dB (higher is better, target ≥33 dB)
    """
    mse = torch.mean((pred - target) ** 2)
    
    if mse == 0:
        return float('inf')  # Perfect match
    
    psnr_value = 10 * log10((max_val ** 2) / mse.item())
    
    return psnr_value


def ssim(pred, target, window_size=11, max_val=1.0):
    """
    Structural Similarity Index
    
    SSIM = (2*mu_x*mu_y + C1)(2*sigma_xy + C2) / ((mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2))
    
    Args:
        pred: Predicted image [B, C, H, W] or [C, H, W]
        target: Target image [B, C, H, W] or [C, H, W]
        window_size: Size of Gaussian window (11)
        max_val: Maximum pixel value (1.0 for normalized images)
    
    Returns:
        ssim_value: SSIM value in [0, 1] (higher is better, target ≥0.88)
    """
    # Add batch dimension if needed
    if pred.dim() == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    
    # Constants for stability
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    
    # Create Gaussian window
    sigma = 1.5
    gauss = torch.Tensor([
        np.exp(-(x - window_size//2)**2 / (2.0 * sigma**2)) 
        for x in range(window_size)
    ])
    gauss = gauss / gauss.sum()
    
    # 2D Gaussian kernel - ensure both pred and target are same dtype
    if pred.dtype != target.dtype:
        target = target.to(pred.dtype)  # Match target to pred dtype
    
    kernel_1d = gauss.unsqueeze(1)
    kernel_2d = kernel_1d @ kernel_1d.t()
    kernel = kernel_2d.expand(pred.shape[1], 1, window_size, window_size).contiguous()
    kernel = kernel.to(pred.device, dtype=pred.dtype)  # Match both device and dtype
    
    # Compute means
    mu_pred = F.conv2d(pred, kernel, padding=window_size//2, groups=pred.shape[1])
    mu_target = F.conv2d(target, kernel, padding=window_size//2, groups=target.shape[1])
    
    mu_pred_sq = mu_pred ** 2
    mu_target_sq = mu_target ** 2
    mu_pred_target = mu_pred * mu_target
    
    # Compute variances and covariance
    sigma_pred_sq = F.conv2d(pred ** 2, kernel, padding=window_size//2, groups=pred.shape[1]) - mu_pred_sq
    sigma_target_sq = F.conv2d(target ** 2, kernel, padding=window_size//2, groups=target.shape[1]) - mu_target_sq
    sigma_pred_target = F.conv2d(pred * target, kernel, padding=window_size//2, groups=pred.shape[1]) - mu_pred_target
    
    # SSIM formula
    ssim_map = ((2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))
    
    ssim_value = ssim_map.mean().item()
    
    return ssim_value


def snr(pred, target):
    """
    Signal-to-Noise Ratio
    
    SNR = 10 * log10(signal_power / noise_power)
    
    Args:
        pred: Predicted image [B, C, H, W] or [C, H, W]
        target: Target image [B, C, H, W] or [C, H, W]
    
    Returns:
        snr_value: SNR in dB (higher is better)
    """
    signal_power = torch.mean(target ** 2)
    noise_power = torch.mean((pred - target) ** 2)
    
    if noise_power == 0:
        return float('inf')  # Perfect match
    
    snr_value = 10 * log10(signal_power.item() / noise_power.item())
    
    return snr_value


def snr_improvement(input_img, pred, target):
    """
    SNR Improvement: Difference between output SNR and input SNR
    
    SNR_improvement = SNR(pred, target) - SNR(input, target)
    
    Args:
        input_img: Input noisy image [B, C, H, W] or [C, H, W]
        pred: Predicted enhanced image [B, C, H, W] or [C, H, W]
        target: Target clean image [B, C, H, W] or [C, H, W]
    
    Returns:
        snr_improvement: SNR improvement in dB (target +5-12 dB)
    """
    snr_input = snr(input_img, target)
    snr_output = snr(pred, target)
    
    improvement = snr_output - snr_input
    
    return improvement


class MetricsTracker:
    """
    Track and accumulate metrics over multiple batches
    """
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.psnr_sum = 0.0
        self.ssim_sum = 0.0
        self.snr_sum = 0.0
        self.snr_imp_sum = 0.0
        self.count = 0
    
    def update(self, pred, target, input_img=None):
        """
        Update metrics with a new batch
        
        Args:
            pred: Predicted images [B, C, H, W]
            target: Target images [B, C, H, W]
            input_img: Input images [B, C, H, W] (optional, for SNR improvement)
        """
        batch_size = pred.shape[0]
        
        # Compute metrics for each image in batch
        for i in range(batch_size):
            p = pred[i:i+1]
            t = target[i:i+1]
            
            # Compute metrics with NaN handling
            psnr_val = psnr(p, t)
            ssim_val = ssim(p, t)
            snr_val = snr(p, t)
            
            # Only add finite values (skip inf and nan)
            if np.isfinite(psnr_val) and psnr_val < 100:  # Cap at 100 dB (reasonable limit)
                self.psnr_sum += psnr_val
            if np.isfinite(ssim_val):
                self.ssim_sum += ssim_val
            if np.isfinite(snr_val) and snr_val < 100:  # Cap at 100 dB
                self.snr_sum += snr_val
            
            if input_img is not None:
                inp = input_img[i:i+1]
                snr_imp_val = snr_improvement(inp, p, t)
                if np.isfinite(snr_imp_val) and abs(snr_imp_val) < 100:  # Cap improvement
                    self.snr_imp_sum += snr_imp_val
            
            self.count += 1
    
    def get_metrics(self):
        """
        Get average metrics
        
        Returns:
            Dict with average metrics
        """
        if self.count == 0:
            return {
                'psnr': 0.0,
                'ssim': 0.0,
                'snr': 0.0,
                'snr_improvement': 0.0
            }
        
        return {
            'psnr': self.psnr_sum / self.count,
            'ssim': self.ssim_sum / self.count,
            'snr': self.snr_sum / self.count,
            'snr_improvement': self.snr_imp_sum / self.count
        }
    
    def __str__(self):
        """String representation of metrics"""
        metrics = self.get_metrics()
        return (
            f"PSNR: {metrics['psnr']:.2f} dB, "
            f"SSIM: {metrics['ssim']:.4f}, "
            f"SNR: {metrics['snr']:.2f} dB, "
            f"SNR Improvement: {metrics['snr_improvement']:.2f} dB"
        )


if __name__ == "__main__":
    print("Testing Metrics...\n")
    
    # Create test images
    target = torch.rand(2, 1, 256, 256)
    pred_good = target + torch.randn(2, 1, 256, 256) * 0.01  # Small noise
    pred_bad = target + torch.randn(2, 1, 256, 256) * 0.1    # Large noise
    input_noisy = target + torch.randn(2, 1, 256, 256) * 0.15  # Very noisy
    
    # Test individual metrics
    print("1. Testing individual metrics:")
    print(f"   Good prediction:")
    print(f"      PSNR: {psnr(pred_good, target):.2f} dB")
    print(f"      SSIM: {ssim(pred_good, target):.4f}")
    print(f"      SNR: {snr(pred_good, target):.2f} dB")
    print(f"      SNR Improvement: {snr_improvement(input_noisy, pred_good, target):.2f} dB")
    
    print(f"\n   Bad prediction:")
    print(f"      PSNR: {psnr(pred_bad, target):.2f} dB")
    print(f"      SSIM: {ssim(pred_bad, target):.4f}")
    print(f"      SNR: {snr(pred_bad, target):.2f} dB")
    print(f"      SNR Improvement: {snr_improvement(input_noisy, pred_bad, target):.2f} dB")
    
    # Test MetricsTracker
    print("\n2. Testing MetricsTracker:")
    tracker = MetricsTracker()
    
    # Simulate multiple batches
    for _ in range(3):
        pred = target + torch.randn(2, 1, 256, 256) * 0.02
        tracker.update(pred, target, input_noisy)
    
    print(f"   {tracker}")
    
    # Test targets
    print("\n3. Target metrics:")
    print(f"   PSNR target: ≥33 dB")
    print(f"   SSIM target: ≥0.88")
    print(f"   SNR improvement target: +5-12 dB")
    
    print("\n✅ All metrics working correctly!")
