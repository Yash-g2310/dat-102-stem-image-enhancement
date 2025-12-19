"""
Segmentation pipeline for comparing traditional preprocessing vs STEM enhancement.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
from .unet import UNet
from .preprocessing import traditional_preprocessing
from .metrics import SegmentationMetrics


class SegmentationPipeline(nn.Module):
    """
    Complete segmentation pipeline with optional enhancement.
    
    Modes:
    1. Without Enhancement: Raw Image → Traditional Preprocessing → U-Net Segmenter
    2. With Enhancement: Raw Image → STEM Enhancer → U-Net Segmenter
    """
    
    def __init__(
        self,
        segmenter: UNet,
        enhancer: Optional[nn.Module] = None,
        preprocessing_method: str = 'atomsegnet',
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            segmenter: Trained U-Net model for segmentation
            enhancer: Optional STEM enhancement model (STEMEnhancementNet)
            preprocessing_method: 'atomsegnet' or 'mos2' for traditional preprocessing
            device: Device to run on
        """
        super().__init__()
        
        self.segmenter = segmenter.to(device)
        self.enhancer = enhancer.to(device) if enhancer is not None else None
        self.preprocessing_method = preprocessing_method
        self.device = device
        
        # Set to eval mode
        self.segmenter.eval()
        if self.enhancer is not None:
            self.enhancer.eval()
    
    def forward(
        self,
        images: torch.Tensor,
        use_enhancement: bool = False,
        return_intermediate: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Run segmentation pipeline.
        
        Args:
            images: (B, 1, H, W) raw input images
            use_enhancement: If True, use STEM enhancer; if False, use traditional preprocessing
            return_intermediate: If True, return preprocessed/enhanced images
        
        Returns:
            outputs: Dictionary containing:
                - 'masks': (B, 1, H, W) predicted segmentation masks
                - 'preprocessed': (B, 1, H, W) preprocessed/enhanced images (if return_intermediate=True)
        """
        images = images.to(self.device)
        
        with torch.no_grad():
            if use_enhancement:
                # Mode 1: STEM Enhancement
                if self.enhancer is None:
                    raise ValueError("Enhancer not provided but use_enhancement=True")
                
                preprocessed = self.enhancer(images)
            else:
                # Mode 2: Traditional Preprocessing
                preprocessed = traditional_preprocessing(images, method=self.preprocessing_method)
                preprocessed = preprocessed.to(self.device)
            
            # Run segmenter
            masks = self.segmenter(preprocessed)
        
        outputs = {'masks': masks}
        
        if return_intermediate:
            outputs['preprocessed'] = preprocessed
        
        return outputs
    
    def predict(
        self,
        images: torch.Tensor,
        use_enhancement: bool = False,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """
        Predict binary masks.
        
        Args:
            images: (B, 1, H, W) raw input images
            use_enhancement: If True, use STEM enhancer
            threshold: Threshold for binarization
        
        Returns:
            binary_masks: (B, 1, H, W) binary masks {0, 1}
        """
        outputs = self.forward(images, use_enhancement=use_enhancement)
        masks = outputs['masks']
        
        binary_masks = (masks > threshold).float()
        
        return binary_masks
    
    def evaluate(
        self,
        dataloader,
        use_enhancement: bool = False,
        save_samples: bool = False,
        num_samples: int = 10
    ) -> Dict:
        """
        Evaluate pipeline on a dataset.
        
        Args:
            dataloader: PyTorch DataLoader with (images, masks) tuples
            use_enhancement: If True, use STEM enhancer
            save_samples: If True, save sample predictions
            num_samples: Number of samples to save
        
        Returns:
            results: Dictionary containing:
                - metrics: Mean metrics (dice, iou, pixel_accuracy, etc.)
                - samples: List of sample predictions (if save_samples=True)
        """
        from tqdm import tqdm
        import time
        
        metrics = SegmentationMetrics()
        samples = []
        
        # Create progress bar
        pbar = tqdm(dataloader, desc="Evaluating", unit="batch")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Run pipeline
            outputs = self.forward(images, use_enhancement=use_enhancement, return_intermediate=save_samples)
            masks = outputs['masks']
            
            # Update metrics
            metrics.update(masks, targets)
            
            # Update progress bar with current metrics
            current_metrics = metrics.compute()
            pbar.set_postfix({
                'Dice': f"{current_metrics['dice']:.4f}",
                'IoU': f"{current_metrics['iou']:.4f}",
                'Acc': f"{current_metrics['pixel_accuracy']:.4f}"
            })
            
            # Save samples
            if save_samples and batch_idx < num_samples:
                sample = {
                    'image': images.cpu(),
                    'target': targets.cpu(),
                    'prediction': masks.cpu(),
                }
                
                if 'preprocessed' in outputs:
                    sample['preprocessed'] = outputs['preprocessed'].cpu()
                
                samples.append(sample)
        
        pbar.close()
        
        results = {
            'metrics': metrics.compute(),
            'detailed_metrics': metrics.compute_detailed(),
        }
        
        if save_samples:
            results['samples'] = samples
        
        return results
    
    def compare_preprocessing(
        self,
        dataloader,
        save_samples: bool = True,
        num_samples: int = 10
    ) -> Dict:
        """
        Compare traditional preprocessing vs STEM enhancement.
        
        Args:
            dataloader: PyTorch DataLoader
            save_samples: If True, save sample predictions for visualization
            num_samples: Number of samples to save
        
        Returns:
            comparison: Dictionary containing:
                - without_enhancement: Results without enhancement
                - with_enhancement: Results with enhancement
                - improvement: Metric improvements (in percentage points)
        """
        print("Evaluating WITHOUT enhancement (traditional preprocessing)...")
        results_without = self.evaluate(
            dataloader,
            use_enhancement=False,
            save_samples=save_samples,
            num_samples=num_samples
        )
        
        print("Evaluating WITH enhancement (STEM enhancer)...")
        results_with = self.evaluate(
            dataloader,
            use_enhancement=True,
            save_samples=save_samples,
            num_samples=num_samples
        )
        
        # Compute improvements
        improvement = {}
        for key in results_without['metrics']:
            if key.endswith('_std'):
                continue
            
            without_val = results_without['metrics'][key]
            with_val = results_with['metrics'][key]
            
            # Absolute improvement (percentage points)
            improvement[f'{key}_abs'] = with_val - without_val
            
            # Relative improvement (percentage)
            if without_val > 0:
                improvement[f'{key}_rel'] = ((with_val - without_val) / without_val) * 100
        
        comparison = {
            'without_enhancement': results_without,
            'with_enhancement': results_with,
            'improvement': improvement,
        }
        
        return comparison


def create_pipeline(
    segmenter_weights_path: str,
    enhancer_weights_path: Optional[str] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    preprocessing_method: str = 'atomsegnet'
) -> SegmentationPipeline:
    """
    Helper function to create a segmentation pipeline.
    
    Args:
        segmenter_weights_path: Path to trained U-Net weights
        enhancer_weights_path: Optional path to STEM enhancer weights
        device: Device to run on
        preprocessing_method: 'atomsegnet' or 'mos2'
    
    Returns:
        pipeline: Configured SegmentationPipeline
    """
    # Create segmenter
    segmenter = UNet(in_channels=1, out_channels=1)
    
    # Load weights
    from .unet import load_atomsegnet_weights
    load_atomsegnet_weights(segmenter, segmenter_weights_path)
    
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
    pipeline = SegmentationPipeline(
        segmenter=segmenter,
        enhancer=enhancer,
        preprocessing_method=preprocessing_method,
        device=device
    )
    
    return pipeline


if __name__ == "__main__":
    # Test pipeline creation
    print("Testing SegmentationPipeline...")
    
    # Create dummy models
    segmenter = UNet(in_channels=1, out_channels=1)
    
    # Create pipeline without enhancer
    pipeline = SegmentationPipeline(
        segmenter=segmenter,
        enhancer=None,
        preprocessing_method='atomsegnet',
        device='cpu'
    )
    
    # Test forward pass
    dummy_images = torch.randn(2, 1, 256, 256)
    
    outputs = pipeline.forward(dummy_images, use_enhancement=False, return_intermediate=True)
    
    print(f"Input shape: {dummy_images.shape}")
    print(f"Output mask shape: {outputs['masks'].shape}")
    print(f"Preprocessed shape: {outputs['preprocessed'].shape}")
    
    print("\nPipeline test passed!")
