"""
Detection pipeline for comparing traditional preprocessing vs STEM enhancement.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
from .metrics import DetectionMetrics


class DetectionPipeline:
    """
    Complete detection pipeline with optional enhancement.
    
    Modes:
    1. Without Enhancement: Raw Image → Traditional Preprocessing → Faster R-CNN
    2. With Enhancement: Raw Image → STEM Enhancer → Faster R-CNN
    """
    
    def __init__(
        self,
        detector: nn.Module,
        enhancer: Optional[nn.Module] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            detector: Trained Faster R-CNN model
            enhancer: Optional STEM enhancement model
            device: Device to run on
        """
        self.detector = detector.to(device)
        self.enhancer = enhancer.to(device) if enhancer is not None else None
        self.device = device
        
        # Set to eval mode
        self.detector.eval()
        if self.enhancer is not None:
            self.enhancer.eval()
    
    def preprocess_for_detection(
        self,
        images: List[torch.Tensor],
        use_enhancement: bool = False
    ) -> List[torch.Tensor]:
        """
        Preprocess images for detection.
        
        Args:
            images: List of (C, H, W) tensors (C=1 or 3)
            use_enhancement: If True, use STEM enhancer
        
        Returns:
            preprocessed: List of (3, H, W) tensors
        """
        if use_enhancement:
            if self.enhancer is None:
                raise ValueError("Enhancer not provided but use_enhancement=True")
            
            # Stack images into batch
            batch = torch.stack(images).to(self.device)
            
            # Check if images are grayscale (1 channel)
            if batch.shape[1] == 3:
                # Extract first channel for enhancement
                batch = batch[:, 0:1, :, :]
            
            # Enhance
            with torch.no_grad():
                enhanced = self.enhancer(batch)
            
            # Convert back to 3-channel (Faster R-CNN expects RGB)
            enhanced_3ch = enhanced.repeat(1, 3, 1, 1)
            
            # Unstack back to list
            preprocessed = [enhanced_3ch[i] for i in range(len(images))]
        else:
            # Traditional preprocessing (already done in dataset)
            # Just ensure 3 channels
            preprocessed = []
            for img in images:
                if img.shape[0] == 1:
                    img = img.repeat(3, 1, 1)
                preprocessed.append(img.to(self.device))
        
        return preprocessed
    
    def detect(
        self,
        images: List[torch.Tensor],
        use_enhancement: bool = False,
        score_threshold: float = 0.5
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Run detection on images.
        
        Args:
            images: List of (C, H, W) tensors
            use_enhancement: If True, use STEM enhancer
            score_threshold: Score threshold for filtering detections
        
        Returns:
            predictions: List of dictionaries with keys:
                - boxes: (N, 4) tensor
                - scores: (N,) tensor
                - labels: (N,) tensor
        """
        # Preprocess
        preprocessed = self.preprocess_for_detection(images, use_enhancement=use_enhancement)
        
        # Run detector
        with torch.no_grad():
            predictions = self.detector(preprocessed)
        
        # Filter by score threshold
        filtered_predictions = []
        for pred in predictions:
            mask = pred['scores'] >= score_threshold
            
            filtered_pred = {
                'boxes': pred['boxes'][mask],
                'scores': pred['scores'][mask],
                'labels': pred['labels'][mask],
            }
            
            filtered_predictions.append(filtered_pred)
        
        return filtered_predictions
    
    def evaluate(
        self,
        dataloader,
        use_enhancement: bool = False,
        score_threshold: float = 0.5,
        save_samples: bool = False,
        num_samples: int = 10
    ) -> Dict:
        """
        Evaluate pipeline on a dataset.
        
        Args:
            dataloader: PyTorch DataLoader with (images, targets) tuples
            use_enhancement: If True, use STEM enhancer
            score_threshold: Score threshold for filtering
            save_samples: If True, save sample predictions
            num_samples: Number of samples to save
        
        Returns:
            results: Dictionary containing:
                - metrics: Detection metrics (mAP, etc.)
                - samples: Sample predictions (if save_samples=True)
        """
        metrics = DetectionMetrics()
        samples = []
        
        for batch_idx, (images, targets) in enumerate(dataloader):
            # Run detection
            predictions = self.detect(images, use_enhancement=use_enhancement, score_threshold=score_threshold)
            
            # Update metrics
            metrics.update(predictions, targets)
            
            # Save samples
            if save_samples and batch_idx < num_samples:
                for i, (img, pred, target) in enumerate(zip(images, predictions, targets)):
                    sample = {
                        'image': img.cpu(),
                        'prediction': {k: v.cpu() for k, v in pred.items()},
                        'target': {k: v.cpu() for k, v in target.items()},
                    }
                    samples.append(sample)
                    
                    if len(samples) >= num_samples:
                        break
        
        # Compute metrics
        results = {
            'metrics': metrics.compute(verbose=True),
        }
        
        if save_samples:
            results['samples'] = samples
        
        return results
    
    def compare_preprocessing(
        self,
        dataloader,
        score_threshold: float = 0.5,
        save_samples: bool = True,
        num_samples: int = 10
    ) -> Dict:
        """
        Compare traditional preprocessing vs STEM enhancement.
        
        Args:
            dataloader: PyTorch DataLoader
            score_threshold: Score threshold
            save_samples: If True, save sample predictions
            num_samples: Number of samples to save
        
        Returns:
            comparison: Dictionary containing:
                - without_enhancement: Results without enhancement
                - with_enhancement: Results with enhancement
                - improvement: Metric improvements
        """
        print("\n" + "="*60)
        print("Evaluating WITHOUT enhancement (traditional preprocessing)...")
        print("="*60)
        
        results_without = self.evaluate(
            dataloader,
            use_enhancement=False,
            score_threshold=score_threshold,
            save_samples=save_samples,
            num_samples=num_samples
        )
        
        print("\n" + "="*60)
        print("Evaluating WITH enhancement (STEM enhancer)...")
        print("="*60)
        
        results_with = self.evaluate(
            dataloader,
            use_enhancement=True,
            score_threshold=score_threshold,
            save_samples=save_samples,
            num_samples=num_samples
        )
        
        # Compute improvements
        improvement = {}
        for key in results_without['metrics']:
            without_val = results_without['metrics'][key]
            with_val = results_with['metrics'][key]
            
            # Absolute improvement
            improvement[f'{key}_abs'] = with_val - without_val
            
            # Relative improvement (percentage)
            if without_val > 0:
                improvement[f'{key}_rel'] = ((with_val - without_val) / without_val) * 100
        
        print("\n" + "="*60)
        print("IMPROVEMENT SUMMARY")
        print("="*60)
        print(f"mAP improvement:       {improvement['map_abs']:+.4f} ({improvement['map_rel']:+.2f}%)")
        print(f"mAP@50 improvement:    {improvement['map_50_abs']:+.4f} ({improvement['map_50_rel']:+.2f}%)")
        print(f"mAP@75 improvement:    {improvement['map_75_abs']:+.4f} ({improvement['map_75_rel']:+.2f}%)")
        print("="*60 + "\n")
        
        comparison = {
            'without_enhancement': results_without,
            'with_enhancement': results_with,
            'improvement': improvement,
        }
        
        return comparison


def create_detection_pipeline(
    detector_weights_path: str,
    enhancer_weights_path: Optional[str] = None,
    num_classes: int = 3,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> DetectionPipeline:
    """
    Helper function to create a detection pipeline.
    
    Args:
        detector_weights_path: Path to trained Faster R-CNN weights
        enhancer_weights_path: Optional path to STEM enhancer weights
        num_classes: Number of detection classes
        device: Device to run on
    
    Returns:
        pipeline: Configured DetectionPipeline
    """
    from .faster_rcnn import create_fasterrcnn_model, load_checkpoint
    
    # Create detector
    detector = create_fasterrcnn_model(
        num_classes=num_classes,
        pretrained=False,  # Will load from checkpoint
        device=device
    )
    
    # Load weights
    load_checkpoint(detector, detector_weights_path, device=device)
    
    # Create enhancer if path provided
    enhancer = None
    if enhancer_weights_path is not None:
        from src.models.stem_enhancer import STEMEnhancementNet
        
        enhancer = STEMEnhancementNet(
            in_channels=1,
            out_channels=1,
            base_channels=48,
            num_rhag_blocks=2
        )
        
        checkpoint = torch.load(enhancer_weights_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            enhancer.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            enhancer.load_state_dict(checkpoint['state_dict'])
        else:
            enhancer.load_state_dict(checkpoint)
        
        print(f"Loaded STEM enhancer from {enhancer_weights_path}")
    
    # Create pipeline
    pipeline = DetectionPipeline(
        detector=detector,
        enhancer=enhancer,
        device=device
    )
    
    return pipeline


if __name__ == "__main__":
    # Test pipeline
    print("Testing DetectionPipeline...")
    
    from .faster_rcnn import create_fasterrcnn_model
    
    # Create detector
    detector = create_fasterrcnn_model(num_classes=3, pretrained=False, device='cpu')
    
    # Create pipeline without enhancer
    pipeline = DetectionPipeline(detector=detector, enhancer=None, device='cpu')
    
    # Test detection
    dummy_images = [torch.randn(3, 256, 256) for _ in range(2)]
    
    predictions = pipeline.detect(dummy_images, use_enhancement=False)
    
    print(f"Number of predictions: {len(predictions)}")
    print(f"First prediction keys: {predictions[0].keys()}")
    
    print("\nPipeline test passed!")
