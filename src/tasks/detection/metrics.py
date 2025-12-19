"""
Detection metrics for evaluating Faster R-CNN performance.
"""

import torch
import numpy as np
from typing import Dict, List
from torchmetrics.detection.mean_ap import MeanAveragePrecision


def compute_map(
    predictions: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, torch.Tensor]],
    iou_thresholds: List[float] = None,
    verbose: bool = True
) -> Dict[str, float]:
    """
    Compute mean Average Precision (mAP) for object detection.
    
    Uses torchmetrics MeanAveragePrecision implementation.
    
    Args:
        predictions: List of prediction dictionaries, each containing:
            - boxes: (N, 4) tensor [x_min, y_min, x_max, y_max]
            - scores: (N,) tensor
            - labels: (N,) tensor
        targets: List of target dictionaries, each containing:
            - boxes: (M, 4) tensor
            - labels: (M,) tensor
        iou_thresholds: IoU thresholds for mAP calculation
                       If None, uses [0.5, 0.55, ..., 0.95] (COCO-style)
        verbose: If True, print detailed metrics
    
    Returns:
        metrics: Dictionary with mAP values:
            - map: Mean AP across all IoU thresholds (COCO mAP)
            - map_50: mAP at IoU=0.5
            - map_75: mAP at IoU=0.75
            - map_small: mAP for small objects
            - map_medium: mAP for medium objects
            - map_large: mAP for large objects
    """
    # Initialize metric
    metric = MeanAveragePrecision(
        iou_thresholds=iou_thresholds,
        class_metrics=True,
    )
    
    # Ensure tensors are on CPU
    preds_cpu = []
    for pred in predictions:
        preds_cpu.append({
            'boxes': pred['boxes'].cpu(),
            'scores': pred['scores'].cpu(),
            'labels': pred['labels'].cpu(),
        })
    
    targets_cpu = []
    for target in targets:
        targets_cpu.append({
            'boxes': target['boxes'].cpu(),
            'labels': target['labels'].cpu(),
        })
    
    # Update metric
    metric.update(preds_cpu, targets_cpu)
    
    # Compute
    results = metric.compute()
    
    # Extract key metrics
    metrics = {
        'map': results['map'].item(),
        'map_50': results['map_50'].item(),
        'map_75': results['map_75'].item(),
        'map_small': results['map_small'].item(),
        'map_medium': results['map_medium'].item(),
        'map_large': results['map_large'].item(),
        'mar_1': results['mar_1'].item(),
        'mar_10': results['mar_10'].item(),
        'mar_100': results['mar_100'].item(),
    }
    
    if verbose:
        print("\n" + "="*50)
        print("Detection Metrics (COCO-style)")
        print("="*50)
        print(f"mAP (IoU=0.50:0.95): {metrics['map']:.4f}")
        print(f"mAP @ IoU=0.50:      {metrics['map_50']:.4f}")
        print(f"mAP @ IoU=0.75:      {metrics['map_75']:.4f}")
        print(f"mAP (small):         {metrics['map_small']:.4f}")
        print(f"mAP (medium):        {metrics['map_medium']:.4f}")
        print(f"mAP (large):         {metrics['map_large']:.4f}")
        print(f"mAR @ 1 det:         {metrics['mar_1']:.4f}")
        print(f"mAR @ 10 dets:       {metrics['mar_10']:.4f}")
        print(f"mAR @ 100 dets:      {metrics['mar_100']:.4f}")
        print("="*50 + "\n")
    
    return metrics


class DetectionMetrics:
    """
    Accumulates detection metrics over a dataset.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all accumulated predictions and targets."""
        self.all_predictions: List[Dict[str, torch.Tensor]] = []
        self.all_targets: List[Dict[str, torch.Tensor]] = []
    
    def update(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]]
    ):
        """
        Update with batch of predictions and targets.
        
        Args:
            predictions: List of prediction dictionaries
            targets: List of target dictionaries
        """
        self.all_predictions.extend(predictions)
        self.all_targets.extend(targets)
    
    def compute(self, verbose: bool = True) -> Dict[str, float]:
        """
        Compute mAP metrics across all accumulated predictions.
        
        Args:
            verbose: If True, print detailed metrics
        
        Returns:
            metrics: Dictionary with mAP values
        """
        if len(self.all_predictions) == 0:
            print("Warning: No predictions to evaluate")
            return {}
        
        return compute_map(
            self.all_predictions,
            self.all_targets,
            verbose=verbose
        )
    
    def compute_per_class(self, class_names: Dict[int, str] = None) -> Dict[str, Dict[str, float]]:
        """
        Compute per-class metrics.
        
        Args:
            class_names: Optional mapping from class IDs to names
        
        Returns:
            per_class_metrics: Dictionary with per-class AP values
        """
        # Use torchmetrics with class_metrics=True
        metric = MeanAveragePrecision(class_metrics=True)
        
        preds_cpu = []
        for pred in self.all_predictions:
            preds_cpu.append({
                'boxes': pred['boxes'].cpu(),
                'scores': pred['scores'].cpu(),
                'labels': pred['labels'].cpu(),
            })
        
        targets_cpu = []
        for target in self.all_targets:
            targets_cpu.append({
                'boxes': target['boxes'].cpu(),
                'labels': target['labels'].cpu(),
            })
        
        metric.update(preds_cpu, targets_cpu)
        results = metric.compute()
        
        # Extract per-class AP
        per_class = {}
        
        if 'map_per_class' in results:
            for class_id, ap in enumerate(results['map_per_class']):
                class_name = class_names.get(class_id, f'class_{class_id}') if class_names else f'class_{class_id}'
                per_class[class_name] = {
                    'ap': ap.item(),
                    'ap_50': results['map_50_per_class'][class_id].item() if 'map_50_per_class' in results else 0.0,
                }
        
        return per_class
    
    def __repr__(self):
        if len(self.all_predictions) == 0:
            return "DetectionMetrics(empty)"
        
        metrics = compute_map(self.all_predictions, self.all_targets, verbose=False)
        
        return (f"DetectionMetrics(\n"
                f"  mAP: {metrics['map']:.4f}\n"
                f"  mAP@50: {metrics['map_50']:.4f}\n"
                f"  mAP@75: {metrics['map_75']:.4f}\n"
                f"  Images: {len(self.all_predictions)}\n"
                f")")


def compute_confusion_matrix(
    predictions: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, torch.Tensor]],
    num_classes: int,
    iou_threshold: float = 0.5
) -> np.ndarray:
    """
    Compute confusion matrix for object detection.
    
    Args:
        predictions: List of predictions
        targets: List of targets
        num_classes: Number of classes (including background)
        iou_threshold: IoU threshold for matching predictions to targets
    
    Returns:
        confusion_matrix: (num_classes, num_classes) array
    """
    confusion = np.zeros((num_classes, num_classes), dtype=np.int32)
    
    for pred, target in zip(predictions, targets):
        pred_boxes = pred['boxes']
        pred_labels = pred['labels']
        pred_scores = pred['scores']
        
        target_boxes = target['boxes']
        target_labels = target['labels']
        
        # Match predictions to targets based on IoU
        matched_targets = set()
        
        for i in range(len(pred_boxes)):
            if pred_scores[i] < 0.5:  # Score threshold
                continue
            
            pred_box = pred_boxes[i]
            pred_label = pred_labels[i].item()
            
            best_iou = 0
            best_target_idx = -1
            
            for j in range(len(target_boxes)):
                if j in matched_targets:
                    continue
                
                target_box = target_boxes[j]
                
                # Compute IoU
                iou = box_iou(pred_box.unsqueeze(0), target_box.unsqueeze(0)).item()
                
                if iou > best_iou:
                    best_iou = iou
                    best_target_idx = j
            
            if best_iou >= iou_threshold:
                # Matched: add to confusion matrix
                target_label = target_labels[best_target_idx].item()
                confusion[target_label, pred_label] += 1
                matched_targets.add(best_target_idx)
            else:
                # False positive: predicted as class, but no matching target
                confusion[0, pred_label] += 1  # Background row
        
        # False negatives: targets not matched
        for j in range(len(target_boxes)):
            if j not in matched_targets:
                target_label = target_labels[j].item()
                confusion[target_label, 0] += 1  # Background column
    
    return confusion


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: (N, 4) tensor
        boxes2: (M, 4) tensor
    
    Returns:
        iou: (N, M) tensor
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # (N, M, 2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # (N, M, 2)
    
    wh = (rb - lt).clamp(min=0)  # (N, M, 2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N, M)
    
    union = area1[:, None] + area2 - inter
    
    iou = inter / union
    
    return iou


if __name__ == "__main__":
    # Test metrics
    print("Testing detection metrics...")
    
    # Create dummy predictions and targets
    predictions = [
        {
            'boxes': torch.tensor([[10, 10, 50, 50], [60, 60, 100, 100]]),
            'scores': torch.tensor([0.9, 0.8]),
            'labels': torch.tensor([1, 2]),
        }
    ]
    
    targets = [
        {
            'boxes': torch.tensor([[12, 12, 52, 52], [65, 65, 105, 105]]),
            'labels': torch.tensor([1, 2]),
        }
    ]
    
    # Test compute_map
    metrics = compute_map(predictions, targets, verbose=True)
    
    print(f"Computed metrics: {metrics}")
    
    # Test DetectionMetrics class
    det_metrics = DetectionMetrics()
    det_metrics.update(predictions, targets)
    
    print(det_metrics)
    
    print("\nMetrics test passed!")
