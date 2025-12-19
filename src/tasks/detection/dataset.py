"""
Dataset class for MoS2 defect detection.
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from typing import List, Dict, Tuple, Optional
import cv2


class MoS2DetectionDataset(Dataset):
    """
    Dataset for MoS2 defect detection with bounding boxes.
    
    Converts segmentation masks to bounding boxes for object detection.
    """
    
    def __init__(
        self,
        image_dir: str,
        annotation_file: Optional[str] = None,
        mask_dir: Optional[str] = None,
        transform=None,
        min_box_area: int = 25,  # Minimum box area in pixels
    ):
        """
        Args:
            image_dir: Directory containing images
            annotation_file: Path to COCO-format annotation JSON (optional)
            mask_dir: Directory containing mask images (alternative to annotations)
            transform: Optional transforms
            min_box_area: Minimum bounding box area to keep
        """
        self.image_dir = image_dir
        self.transform = transform
        self.min_box_area = min_box_area
        
        # Load annotations or masks
        if annotation_file is not None:
            self.load_coco_annotations(annotation_file)
        elif mask_dir is not None:
            self.load_from_masks(mask_dir)
        else:
            raise ValueError("Either annotation_file or mask_dir must be provided")
    
    def load_coco_annotations(self, annotation_file: str):
        """Load COCO format annotations."""
        with open(annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        self.images = coco_data['images']
        self.annotations = coco_data['annotations']
        self.categories = coco_data['categories']
        
        # Build image_id to annotations mapping
        self.image_to_anns = {}
        for ann in self.annotations:
            img_id = ann['image_id']
            if img_id not in self.image_to_anns:
                self.image_to_anns[img_id] = []
            self.image_to_anns[img_id].append(ann)
        
        print(f"Loaded {len(self.images)} images with {len(self.annotations)} annotations")
    
    def load_from_masks(self, mask_dir: str):
        """
        Load from mask images (alternative to COCO annotations).
        
        Assumes:
        - Masks are PNG files with same names as images
        - Mask values: 0 (background), 1 (impurity), 2 (void)
        """
        image_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith(('.png', '.jpg', '.tif'))])
        
        self.images = []
        self.masks = []
        
        for img_file in image_files:
            img_path = os.path.join(self.image_dir, img_file)
            
            # Look for corresponding mask
            mask_name = os.path.splitext(img_file)[0] + '_mask.png'
            mask_path = os.path.join(mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                self.images.append({
                    'id': len(self.images),
                    'file_name': img_file,
                    'path': img_path,
                })
                self.masks.append(mask_path)
        
        print(f"Loaded {len(self.images)} images with masks from {mask_dir}")
    
    def mask_to_boxes(self, mask: np.ndarray) -> Tuple[List[List[int]], List[int]]:
        """
        Convert segmentation mask to bounding boxes.
        
        Args:
            mask: (H, W) array with values {0, 1, 2, ...}
                  0 = background
                  1 = defect class 1 (impurity)
                  2 = defect class 2 (void)
        
        Returns:
            boxes: List of [x_min, y_min, x_max, y_max]
            labels: List of class labels (1, 2, ...)
        """
        boxes = []
        labels = []
        
        # Get unique classes (excluding background=0)
        unique_classes = np.unique(mask)
        unique_classes = unique_classes[unique_classes > 0]
        
        for class_id in unique_classes:
            # Get binary mask for this class
            class_mask = (mask == class_id).astype(np.uint8)
            
            # Find connected components
            num_labels, label_map = cv2.connectedComponents(class_mask)
            
            # Extract bounding box for each component
            for component_id in range(1, num_labels):  # Skip background (0)
                component_mask = (label_map == component_id).astype(np.uint8)
                
                # Find contours
                contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if len(contours) == 0:
                    continue
                
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contours[0])
                
                # Filter small boxes
                if w * h < self.min_box_area:
                    continue
                
                boxes.append([x, y, x + w, y + h])
                labels.append(int(class_id))
        
        return boxes, labels
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get image and target.
        
        Returns:
            image: (C, H, W) tensor
            target: Dictionary with keys:
                - boxes: (N, 4) tensor [x_min, y_min, x_max, y_max]
                - labels: (N,) tensor
                - image_id: int
                - area: (N,) tensor
                - iscrowd: (N,) tensor (all zeros)
        """
        img_info = self.images[idx]
        
        # Load image
        if 'path' in img_info:
            img_path = img_info['path']
        else:
            img_path = os.path.join(self.image_dir, img_info['file_name'])
        
        image = Image.open(img_path).convert('L')  # Grayscale
        image = np.array(image, dtype=np.float32) / 255.0
        
        # Convert to 3-channel (Faster R-CNN expects 3 channels)
        image = np.stack([image, image, image], axis=0)
        
        # Get boxes and labels
        if hasattr(self, 'masks'):
            # Load from mask file
            mask = Image.open(self.masks[idx])
            mask = np.array(mask, dtype=np.uint8)
            
            boxes, labels = self.mask_to_boxes(mask)
        else:
            # Load from COCO annotations
            img_id = img_info['id']
            anns = self.image_to_anns.get(img_id, [])
            
            boxes = []
            labels = []
            
            for ann in anns:
                bbox = ann['bbox']  # [x, y, width, height]
                x, y, w, h = bbox
                
                if w * h < self.min_box_area:
                    continue
                
                boxes.append([x, y, x + w, y + h])
                labels.append(ann['category_id'])
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Compute areas
        if len(boxes) > 0:
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        else:
            area = torch.zeros(0, dtype=torch.float32)
        
        # Create target
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([idx]),
            'area': area,
            'iscrowd': torch.zeros(len(boxes), dtype=torch.int64),
        }
        
        # Apply transforms
        if self.transform is not None:
            image, target = self.transform(image, target)
        
        image = torch.from_numpy(image).float()
        
        return image, target


def collate_fn(batch):
    """
    Custom collate function for Faster R-CNN.
    
    Args:
        batch: List of (image, target) tuples
    
    Returns:
        images: List of tensors
        targets: List of dictionaries
    """
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    
    return images, targets


def create_dataloaders(
    train_image_dir: str,
    val_image_dir: str,
    train_annotation_file: Optional[str] = None,
    val_annotation_file: Optional[str] = None,
    train_mask_dir: Optional[str] = None,
    val_mask_dir: Optional[str] = None,
    batch_size: int = 4,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        train_image_dir: Training images directory
        val_image_dir: Validation images directory
        train_annotation_file: Training COCO annotations (optional)
        val_annotation_file: Validation COCO annotations (optional)
        train_mask_dir: Training masks directory (alternative to annotations)
        val_mask_dir: Validation masks directory (alternative to annotations)
        batch_size: Batch size
        num_workers: Number of workers
    
    Returns:
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
    """
    train_dataset = MoS2DetectionDataset(
        image_dir=train_image_dir,
        annotation_file=train_annotation_file,
        mask_dir=train_mask_dir,
    )
    
    val_dataset = MoS2DetectionDataset(
        image_dir=val_image_dir,
        annotation_file=val_annotation_file,
        mask_dir=val_mask_dir,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    
    print(f"Created dataloaders:")
    print(f"  Train: {len(train_dataset)} images, {len(train_loader)} batches")
    print(f"  Val: {len(val_dataset)} images, {len(val_loader)} batches")
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset creation
    print("Testing MoS2DetectionDataset...")
    
    # Test mask_to_boxes function
    dummy_mask = np.zeros((256, 256), dtype=np.uint8)
    dummy_mask[50:100, 50:100] = 1  # Impurity
    dummy_mask[150:200, 150:180] = 2  # Void
    
    dataset = MoS2DetectionDataset.__new__(MoS2DetectionDataset)
    dataset.min_box_area = 25
    
    boxes, labels = dataset.mask_to_boxes(dummy_mask)
    
    print(f"Boxes: {boxes}")
    print(f"Labels: {labels}")
    
    print("\nDataset test passed!")
