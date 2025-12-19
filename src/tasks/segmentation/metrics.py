"""
Segmentation metrics for evaluating model performance.
"""

import torch
import numpy as np
from typing import Dict, List


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    """
    Compute Dice coefficient (F1 score) for binary segmentation.
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    
    Args:
        pred: (B, 1, H, W) predicted masks, values in [0, 1]
        target: (B, 1, H, W) ground truth masks, values in {0, 1}
        smooth: Smoothing term to avoid division by zero
    
    Returns:
        dice: Dice coefficient, float in [0, 1]
    """
    # Threshold predictions at 0.5
    pred_binary = (pred > 0.5).float()
    
    # Flatten
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum()
    
    dice = (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice.item()


def iou_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    """
    Compute Intersection over Union (IoU/Jaccard index).
    
    IoU = |X ∩ Y| / |X ∪ Y|
    
    Args:
        pred: (B, 1, H, W) predicted masks, values in [0, 1]
        target: (B, 1, H, W) ground truth masks, values in {0, 1}
        smooth: Smoothing term to avoid division by zero
    
    Returns:
        iou: IoU score, float in [0, 1]
    """
    # Threshold predictions at 0.5
    pred_binary = (pred > 0.5).float()
    
    # Flatten
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute pixel-wise accuracy.
    
    Accuracy = (TP + TN) / (TP + TN + FP + FN)
    
    Args:
        pred: (B, 1, H, W) predicted masks, values in [0, 1]
        target: (B, 1, H, W) ground truth masks, values in {0, 1}
    
    Returns:
        accuracy: Pixel accuracy, float in [0, 1]
    """
    # Threshold predictions at 0.5
    pred_binary = (pred > 0.5).float()
    
    # Flatten
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    # Compute correct predictions
    correct = (pred_flat == target_flat).sum()
    total = pred_flat.numel()
    
    accuracy = correct.float() / total
    
    return accuracy.item()


def precision_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    """
    Compute precision (positive predictive value).
    
    Precision = TP / (TP + FP)
    
    Args:
        pred: (B, 1, H, W) predicted masks, values in [0, 1]
        target: (B, 1, H, W) ground truth masks, values in {0, 1}
        smooth: Smoothing term to avoid division by zero
    
    Returns:
        precision: float in [0, 1]
    """
    pred_binary = (pred > 0.5).float()
    
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    true_positive = (pred_flat * target_flat).sum()
    predicted_positive = pred_flat.sum()
    
    precision = (true_positive + smooth) / (predicted_positive + smooth)
    
    return precision.item()


def recall_score(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    """
    Compute recall (sensitivity, true positive rate).
    
    Recall = TP / (TP + FN)
    
    Args:
        pred: (B, 1, H, W) predicted masks, values in [0, 1]
        target: (B, 1, H, W) ground truth masks, values in {0, 1}
        smooth: Smoothing term to avoid division by zero
    
    Returns:
        recall: float in [0, 1]
    """
    pred_binary = (pred > 0.5).float()
    
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    true_positive = (pred_flat * target_flat).sum()
    actual_positive = target_flat.sum()
    
    recall = (true_positive + smooth) / (actual_positive + smooth)
    
    return recall.item()


class SegmentationMetrics:
    """
    Accumulates segmentation metrics over a dataset.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.dice_scores: List[float] = []
        self.iou_scores: List[float] = []
        self.pixel_accuracies: List[float] = []
        self.precisions: List[float] = []
        self.recalls: List[float] = []
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Update metrics with a batch of predictions.
        
        Args:
            pred: (B, 1, H, W) predicted masks
            target: (B, 1, H, W) ground truth masks
        """
        # Compute metrics for this batch
        dice = dice_coefficient(pred, target)
        iou = iou_score(pred, target)
        accuracy = pixel_accuracy(pred, target)
        precision = precision_score(pred, target)
        recall = recall_score(pred, target)
        
        # Accumulate
        self.dice_scores.append(dice)
        self.iou_scores.append(iou)
        self.pixel_accuracies.append(accuracy)
        self.precisions.append(precision)
        self.recalls.append(recall)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute mean metrics across all batches.
        
        Returns:
            metrics: Dictionary with mean values
        """
        return {
            'dice': np.mean(self.dice_scores),
            'iou': np.mean(self.iou_scores),
            'pixel_accuracy': np.mean(self.pixel_accuracies),
            'precision': np.mean(self.precisions),
            'recall': np.mean(self.recalls),
            'dice_std': np.std(self.dice_scores),
            'iou_std': np.std(self.iou_scores),
        }
    
    def compute_detailed(self) -> Dict[str, any]:
        """
        Compute both mean and per-sample metrics.
        
        Returns:
            detailed_metrics: Dictionary with mean, std, and all samples
        """
        return {
            'mean': {
                'dice': np.mean(self.dice_scores),
                'iou': np.mean(self.iou_scores),
                'pixel_accuracy': np.mean(self.pixel_accuracies),
                'precision': np.mean(self.precisions),
                'recall': np.mean(self.recalls),
            },
            'std': {
                'dice': np.std(self.dice_scores),
                'iou': np.std(self.iou_scores),
                'pixel_accuracy': np.std(self.pixel_accuracies),
                'precision': np.std(self.precisions),
                'recall': np.std(self.recalls),
            },
            'all_samples': {
                'dice': self.dice_scores,
                'iou': self.iou_scores,
                'pixel_accuracy': self.pixel_accuracies,
                'precision': self.precisions,
                'recall': self.recalls,
            }
        }
    
    def __repr__(self):
        if len(self.dice_scores) == 0:
            return "SegmentationMetrics(empty)"
        
        metrics = self.compute()
        return (f"SegmentationMetrics(\n"
                f"  Dice: {metrics['dice']:.4f} ± {metrics['dice_std']:.4f}\n"
                f"  IoU: {metrics['iou']:.4f} ± {metrics['iou_std']:.4f}\n"
                f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f}\n"
                f"  Precision: {metrics['precision']:.4f}\n"
                f"  Recall: {metrics['recall']:.4f}\n"
                f"  Samples: {len(self.dice_scores)}\n"
                f")")


if __name__ == "__main__":
    # Test metrics
    print("Testing segmentation metrics...")
    
    # Create dummy data
    pred = torch.randn(2, 1, 64, 64).sigmoid()  # Random predictions
    target = (torch.randn(2, 1, 64, 64) > 0).float()  # Random binary masks
    
    # Test individual metrics
    print(f"Dice: {dice_coefficient(pred, target):.4f}")
    print(f"IoU: {iou_score(pred, target):.4f}")
    print(f"Pixel Accuracy: {pixel_accuracy(pred, target):.4f}")
    print(f"Precision: {precision_score(pred, target):.4f}")
    print(f"Recall: {recall_score(pred, target):.4f}")
    
    # Test SegmentationMetrics class
    print("\nTesting SegmentationMetrics class...")
    metrics = SegmentationMetrics()
    
    for i in range(5):
        pred = torch.randn(2, 1, 64, 64).sigmoid()
        target = (torch.randn(2, 1, 64, 64) > 0).float()
        metrics.update(pred, target)
    
    print(metrics)
    
    detailed = metrics.compute_detailed()
    print(f"\nDetailed metrics: {detailed['mean']}")
