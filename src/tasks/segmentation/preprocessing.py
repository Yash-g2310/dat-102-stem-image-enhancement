"""
Traditional preprocessing methods from AtomSegNet/MoS2 papers.
Used for baseline comparison.
"""

import cv2
import numpy as np
import torch
from scipy import ndimage


def traditional_preprocessing(images, method='atomsegnet'):
    """
    Apply traditional STEM preprocessing pipeline.
    
    Args:
        images: (B, 1, H, W) tensor or numpy array
        method: 'atomsegnet' or 'mos2'
    
    Returns:
        preprocessed: (B, 1, H, W) tensor
    """
    # Convert to numpy if tensor
    if torch.is_tensor(images):
        imgs_np = images.cpu().numpy()
    else:
        imgs_np = images
    
    processed = []
    
    for img in imgs_np:
        img = img.squeeze()  # Remove channel dimension
        
        if method == 'atomsegnet':
            img_processed = atomsegnet_preprocessing(img)
        elif method == 'mos2':
            img_processed = mos2_preprocessing(img)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        processed.append(img_processed)
    
    # Convert back to tensor
    processed = np.array(processed)[:, np.newaxis, :, :]
    return torch.from_numpy(processed).float()


def atomsegnet_preprocessing(image):
    """
    Apply AtomSegNet's traditional preprocessing pipeline.
    
    Steps:
    1. Background flattening (approximate with large Gaussian)
    2. Gaussian filtering (sigma=0.8)
    3. CLAHE contrast enhancement
    4. Normalization
    
    Args:
        image: (H, W) numpy array
    
    Returns:
        processed: (H, W) numpy array, normalized to [0, 1]
    """
    # Ensure float
    img = image.astype(np.float32)
    
    # Step 1: Background flattening (approximate with large Gaussian)
    # In the paper, they use polynomial fitting, but Gaussian is faster
    background = ndimage.gaussian_filter(img, sigma=10)
    img_flat = img - background
    
    # Rescale to [0, 1] after background subtraction
    img_flat = img_flat - img_flat.min()
    if img_flat.max() > 0:
        img_flat = img_flat / img_flat.max()
    
    # Step 2: Gaussian filtering for noise reduction
    img_filtered = ndimage.gaussian_filter(img_flat, sigma=0.8)
    
    # Step 3: CLAHE contrast enhancement
    # Convert to uint8 for CLAHE
    img_uint8 = (img_filtered * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_uint8)
    
    # Step 4: Normalize to [0, 1]
    img_norm = img_clahe.astype(np.float32) / 255.0
    
    return img_norm


def mos2_preprocessing(image):
    """
    Apply MoS2's traditional preprocessing pipeline.
    
    Steps:
    1. FFT-based circular masking (low-pass filter)
    2. Background flattening
    3. Histogram equalization
    4. Normalization
    
    Args:
        image: (H, W) numpy array
    
    Returns:
        processed: (H, W) numpy array, normalized to [0, 1]
    """
    # Ensure float
    img = image.astype(np.float32)
    
    # Step 1: FFT-based low-pass filtering
    img_fft = np.fft.fft2(img)
    img_fft_shifted = np.fft.fftshift(img_fft)
    
    # Create circular mask (low-pass filter)
    h, w = img.shape
    center_y, center_x = h // 2, w // 2
    radius = min(h, w) // 4  # Filter out high frequencies
    
    y, x = np.ogrid[:h, :w]
    mask = ((y - center_y)**2 + (x - center_x)**2) <= radius**2
    mask = mask.astype(np.float32)
    
    # Apply mask
    img_fft_filtered = img_fft_shifted * mask
    
    # Inverse FFT
    img_fft_unshifted = np.fft.ifftshift(img_fft_filtered)
    img_filtered = np.abs(np.fft.ifft2(img_fft_unshifted))
    
    # Step 2: Background flattening
    background = ndimage.gaussian_filter(img_filtered, sigma=10)
    img_flat = img_filtered - background
    
    # Rescale
    img_flat = img_flat - img_flat.min()
    if img_flat.max() > 0:
        img_flat = img_flat / img_flat.max()
    
    # Step 3: Histogram equalization
    img_uint8 = (img_flat * 255).astype(np.uint8)
    img_eq = cv2.equalizeHist(img_uint8)
    
    # Step 4: Normalize
    img_norm = img_eq.astype(np.float32) / 255.0
    
    return img_norm


def fast_preprocessing(images):
    """
    Simplified fast preprocessing (just Gaussian + normalization).
    Use this if traditional_preprocessing is too slow.
    
    Args:
        images: (B, 1, H, W) tensor
    
    Returns:
        preprocessed: (B, 1, H, W) tensor
    """
    imgs_np = images.cpu().numpy()
    processed = []
    
    for img in imgs_np:
        img = img.squeeze()
        
        # Gaussian filter
        img_filtered = ndimage.gaussian_filter(img, sigma=0.8)
        
        # Normalize
        img_norm = (img_filtered - img_filtered.min()) / (img_filtered.max() - img_filtered.min() + 1e-8)
        
        processed.append(img_norm)
    
    processed = np.array(processed)[:, np.newaxis, :, :]
    return torch.from_numpy(processed).float()


if __name__ == "__main__":
    # Test preprocessing
    import matplotlib.pyplot as plt
    
    # Create synthetic noisy image
    img = np.random.randn(256, 256) * 0.1 + 0.5
    img = np.clip(img, 0, 1)
    
    # Apply preprocessing
    img_atomsegnet = atomsegnet_preprocessing(img)
    img_mos2 = mos2_preprocessing(img)
    
    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original')
    axes[1].imshow(img_atomsegnet, cmap='gray')
    axes[1].set_title('AtomSegNet Preprocessing')
    axes[2].imshow(img_mos2, cmap='gray')
    axes[2].set_title('MoS2 Preprocessing')
    plt.show()
