"""
TEM-ImageNet Dataset Loader
Handles loading of STEM images with multiple targets for multi-stage supervision

Dataset structure:
- image/: Noisy input images with background
- noBackgroundnoNoise/: Clean images without background or noise (for bottleneck/decoder)
- noNoiseNoBackgroundSuperresolution/: Super-resolution clean images (for final output)
"""


import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
from pathlib import Path

# --- Move SimpleDataset to top-level scope for pickling ---
class SimpleDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        x, y = self.data[idx]
        if self.transform:
            x, y = self.transform(x, y)
        return x, y


class TEMImageNetDataset(Dataset):
    """
    TEM-ImageNet Dataset for STEM image enhancement
    
    Args:
        root_dir: Path to TEM-ImageNet-v1.3 directory
        split: 'train' or 'val'
        patch_size: Size of extracted patches (256)
        augment: Whether to apply data augmentation
        train_ratio: Ratio of training samples (0.8)
        seed: Random seed for reproducibility
    """
    def __init__(
        self,
        root_dir,
        split='train',
        patch_size=256,
        augment=True,
        train_ratio=0.8,
        seed=42
    ):
        super().__init__()
        
        self.root_dir = Path(root_dir)
        self.split = split
        self.patch_size = patch_size
        self.augment = augment and (split == 'train')
        
        # Dataset folders
        self.input_dir = self.root_dir / 'image'
        self.target_clean_dir = self.root_dir / 'noBackgroundnoNoise'
        self.target_sr_dir = self.root_dir / 'noNoiseNoBackgroundSuperresolution'
        
        # Verify directories exist
        assert self.input_dir.exists(), f"Input directory not found: {self.input_dir}"
        assert self.target_clean_dir.exists(), f"Target clean directory not found: {self.target_clean_dir}"
        assert self.target_sr_dir.exists(), f"Target SR directory not found: {self.target_sr_dir}"
        
        # Get all image filenames
        all_image_files = sorted([f.name for f in self.input_dir.glob('*.png')])
        
        # Apply dataset fraction if train_ratio < 0.1 (use as total dataset fraction)
        random.seed(seed)
        if train_ratio < 0.1:
            # Use train_ratio as the fraction of total dataset to use
            n_subset = int(len(all_image_files) * train_ratio)
            indices_subset = list(range(len(all_image_files)))
            random.shuffle(indices_subset)
            all_image_files = [all_image_files[i] for i in indices_subset[:n_subset]]
            # Then split 80/20 for train/val within this subset
            actual_train_ratio = 0.8
        else:
            actual_train_ratio = train_ratio
        
        # Split into train/val
        n_total = len(all_image_files)
        n_train = int(n_total * actual_train_ratio)
        
        # Shuffle and split
        indices = list(range(n_total))
        random.shuffle(indices)
        
        if split == 'train':
            self.indices = indices[:n_train]
        else:  # val
            self.indices = indices[n_train:]
        
        self.image_files = [all_image_files[i] for i in self.indices]
        
        print(f"✅ TEM-ImageNet {split} dataset initialized:")
        print(f"   Total images: {len(self.image_files)}")
        print(f"   Patch size: {patch_size}×{patch_size}")
        print(f"   Augmentation: {self.augment}")
    
    def __len__(self):
        return len(self.image_files)
    
    def load_image(self, path):
        """Load grayscale image and convert to tensor"""
        img = Image.open(path).convert('L')  # Convert to grayscale
        img = np.array(img, dtype=np.float32) / 255.0  # Normalize to [0, 1]
        img = torch.from_numpy(img).unsqueeze(0)  # Add channel dimension [1, H, W]
        return img
    
    def random_crop(self, *images):
        """Random crop all images to patch_size"""
        # Get dimensions
        h, w = images[0].shape[1], images[0].shape[2]
        
        # If image is smaller than patch_size, pad it
        if h < self.patch_size or w < self.patch_size:
            pad_h = max(0, self.patch_size - h)
            pad_w = max(0, self.patch_size - w)
            images = [TF.pad(img, [0, 0, pad_w, pad_h], fill=0) for img in images]
            h, w = images[0].shape[1], images[0].shape[2]
        
        # Random crop
        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)
        
        cropped = []
        for img in images:
            cropped.append(TF.crop(img, top, left, self.patch_size, self.patch_size))
        
        return tuple(cropped)
    
    def center_crop(self, *images):
        """Center crop all images to patch_size"""
        # Get dimensions
        h, w = images[0].shape[1], images[0].shape[2]
        
        # If image is smaller than patch_size, pad it
        if h < self.patch_size or w < self.patch_size:
            pad_h = max(0, self.patch_size - h)
            pad_w = max(0, self.patch_size - w)
            images = [TF.pad(img, [0, 0, pad_w, pad_h], fill=0) for img in images]
            h, w = images[0].shape[1], images[0].shape[2]
        
        # Center crop
        top = (h - self.patch_size) // 2
        left = (w - self.patch_size) // 2
        
        cropped = []
        for img in images:
            cropped.append(TF.crop(img, top, left, self.patch_size, self.patch_size))
        
        return tuple(cropped)
    
    def augment_images(self, *images):
        """
        Apply synchronized augmentation to all images
        - Random rotation (0°, 90°, 180°, 270°)
        - Random horizontal flip
        - Random vertical flip
        - Random brightness/contrast (input only)
        """
        # Random rotation
        angle = random.choice([0, 90, 180, 270])
        images = [TF.rotate(img, angle) for img in images]
        
        # Random horizontal flip
        if random.random() > 0.5:
            images = [TF.hflip(img) for img in images]
        
        # Random vertical flip
        if random.random() > 0.5:
            images = [TF.vflip(img) for img in images]
        
        # Random brightness/contrast for input only
        input_img = images[0]
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            input_img = TF.adjust_brightness(input_img, brightness_factor)
        if random.random() > 0.5:
            contrast_factor = random.uniform(0.8, 1.2)
            input_img = TF.adjust_contrast(input_img, contrast_factor)
        
        images[0] = input_img
        
        return tuple(images)
    
    def __getitem__(self, idx):
        """
        Get a training sample
        
        Returns:
            Dict with keys:
                'input': Noisy input image [1, H, W]
                'target_clean': Clean image for bottleneck/decoder [1, H, W]
                'target_sr': Super-resolution clean image for final output [1, H, W]
                'filename': Image filename
        """
        filename = self.image_files[idx]
        
        # Load images
        input_img = self.load_image(self.input_dir / filename)
        target_clean = self.load_image(self.target_clean_dir / filename)
        target_sr = self.load_image(self.target_sr_dir / filename)
        
        # Crop to patch_size
        if self.split == 'train':
            input_img, target_clean, target_sr = self.random_crop(input_img, target_clean, target_sr)
        else:
            input_img, target_clean, target_sr = self.center_crop(input_img, target_clean, target_sr)
        
        # Augmentation (only for training)
        if self.augment:
            input_img, target_clean, target_sr = self.augment_images(input_img, target_clean, target_sr)
        
        return {
            'input': input_img,
            'target_clean': target_clean,      # For bottleneck and decoder stages
            'target_sr': target_sr,             # For final output
            'filename': filename
        }


def create_dataloaders(
    root_dir,
    batch_size=2,
    patch_size=256,
    num_workers=4,
    train_ratio=0.8,
    seed=42
):
    """
    Create train and validation dataloaders
    
    Args:
        root_dir: Path to TEM-ImageNet-v1.3 directory
        batch_size: Batch size for training
        patch_size: Size of extracted patches
        num_workers: Number of dataloader workers
        train_ratio: Ratio of training samples
        seed: Random seed
    
    Returns:
        train_loader, val_loader
    """
    # Create datasets
    train_dataset = TEMImageNetDataset(
        root_dir=root_dir,
        split='train',
        patch_size=patch_size,
        augment=True,
        train_ratio=train_ratio,
        seed=seed
    )
    
    val_dataset = TEMImageNetDataset(
        root_dir=root_dir,
        split='val',
        patch_size=patch_size,
        augment=False,
        train_ratio=train_ratio,
        seed=seed
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop last incomplete batch
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    print(f"\n✅ Dataloaders created:")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Batch size: {batch_size}")
    
    return train_loader, val_loader


if __name__ == "__main__":
    print("Testing TEM-ImageNet Dataset...\n")
    
    # Dataset path
    root_dir = "datasets/TEM-ImageNet-v1.3"
    
    if not os.path.exists(root_dir):
        print(f"❌ Dataset not found at: {root_dir}")
        print("   Please ensure TEM-ImageNet-v1.3 is downloaded.")
        exit(1)
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        root_dir=root_dir,
        batch_size=2,
        patch_size=256,
        num_workers=0,  # Set to 0 for testing on Windows
        train_ratio=0.8,
        seed=42
    )
    
    # Test loading a batch
    print("\n📦 Testing batch loading...")
    batch = next(iter(train_loader))
    
    print(f"\nBatch contents:")
    print(f"   Input shape: {batch['input'].shape}")
    print(f"   Target clean shape: {batch['target_clean'].shape}")
    print(f"   Target SR shape: {batch['target_sr'].shape}")
    print(f"   Filenames: {batch['filename'][:2]}")
    
    # Check value ranges
    print(f"\nValue ranges:")
    print(f"   Input: [{batch['input'].min():.4f}, {batch['input'].max():.4f}]")
    print(f"   Target clean: [{batch['target_clean'].min():.4f}, {batch['target_clean'].max():.4f}]")
    print(f"   Target SR: [{batch['target_sr'].min():.4f}, {batch['target_sr'].max():.4f}]")
    
    # Test validation loader
    print("\n📦 Testing validation batch...")
    val_batch = next(iter(val_loader))
    print(f"   Val input shape: {val_batch['input'].shape}")
    
    print("\n✅ Dataset and dataloaders working correctly!")
