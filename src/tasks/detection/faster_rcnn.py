"""
Faster R-CNN model for defect detection in MoS2 STEM images.
"""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from dataclasses import dataclass
from typing import Optional


@dataclass
class FasterRCNNConfig:
    """Configuration for Faster R-CNN model."""
    num_classes: int = 3  # Background + 2 defect types (impurity, void)
    pretrained_backbone: bool = True
    trainable_backbone_layers: int = 0  # 0 = freeze all backbone layers
    min_size: int = 256  # Minimum image size
    max_size: int = 512  # Maximum image size
    rpn_nms_thresh: float = 0.7  # NMS threshold for RPN
    box_nms_thresh: float = 0.5  # NMS threshold for box predictions
    box_score_thresh: float = 0.05  # Score threshold for box predictions


def create_fasterrcnn_model(
    num_classes: int = 3,
    pretrained: bool = True,
    trainable_backbone_layers: int = 0,
    config: Optional[FasterRCNNConfig] = None,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> nn.Module:
    """
    Create a Faster R-CNN model with ResNet50-FPN backbone.
    
    Args:
        num_classes: Number of classes (including background)
                    Default: 3 (background, impurity, void)
        pretrained: If True, load COCO pretrained weights
        trainable_backbone_layers: Number of trainable backbone layers (0-5)
                                  0 = freeze entire backbone
                                  5 = train entire backbone
        config: Optional FasterRCNNConfig for fine-grained control
        device: Device to load model on
    
    Returns:
        model: Faster R-CNN model
    """
    if config is None:
        config = FasterRCNNConfig(
            num_classes=num_classes,
            trainable_backbone_layers=trainable_backbone_layers
        )
    
    # Load pretrained Faster R-CNN with ResNet50-FPN backbone
    # This includes COCO pretrained weights
    weights = "DEFAULT" if pretrained else None
    
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=config.trainable_backbone_layers,
        min_size=config.min_size,
        max_size=config.max_size,
        rpn_nms_thresh=config.rpn_nms_thresh,
        box_nms_thresh=config.box_nms_thresh,
        box_score_thresh=config.box_score_thresh,
    )
    
    # Replace the classifier head for our custom number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        config.num_classes
    )
    
    # Print model info
    if pretrained:
        print(f"Loaded Faster R-CNN with COCO pretrained weights")
    
    if config.trainable_backbone_layers == 0:
        print(f"Backbone frozen (all layers)")
    else:
        print(f"Backbone partially trainable ({config.trainable_backbone_layers} layers)")
    
    print(f"Modified for {config.num_classes} classes (including background)")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params / 1e6:.2f}M")
    print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")
    
    model = model.to(device)
    
    return model


def freeze_backbone(model: nn.Module):
    """
    Freeze all backbone layers (ResNet50-FPN).
    
    Args:
        model: Faster R-CNN model
    """
    for name, param in model.named_parameters():
        if 'backbone' in name:
            param.requires_grad = False
    
    print("Backbone frozen")


def unfreeze_backbone(model: nn.Module, num_layers: int = 5):
    """
    Unfreeze top N layers of the backbone.
    
    Args:
        model: Faster R-CNN model
        num_layers: Number of layers to unfreeze (1-5)
    """
    # First freeze all
    freeze_backbone(model)
    
    # Then unfreeze top layers
    if num_layers > 0:
        # ResNet50 has 5 layer groups (layer1-4 + stem)
        # Unfreeze from the end
        unfreeze_names = []
        
        if num_layers >= 1:
            unfreeze_names.append('backbone.body.layer4')
        if num_layers >= 2:
            unfreeze_names.append('backbone.body.layer3')
        if num_layers >= 3:
            unfreeze_names.append('backbone.body.layer2')
        if num_layers >= 4:
            unfreeze_names.append('backbone.body.layer1')
        if num_layers >= 5:
            unfreeze_names.append('backbone.body.conv1')
            unfreeze_names.append('backbone.body.bn1')
        
        for name, param in model.named_parameters():
            for unfreeze_name in unfreeze_names:
                if unfreeze_name in name:
                    param.requires_grad = True
        
        print(f"Unfroze top {num_layers} backbone layers")


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: str = 'cuda'):
    """
    Load model checkpoint.
    
    Args:
        model: Faster R-CNN model
        checkpoint_path: Path to checkpoint file
        device: Device to load on
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    print(f"Loaded checkpoint from {checkpoint_path}")
    
    # Return additional info if available
    info = {}
    if 'epoch' in checkpoint:
        info['epoch'] = checkpoint['epoch']
    if 'metrics' in checkpoint:
        info['metrics'] = checkpoint['metrics']
    
    return info


def save_checkpoint(
    model: nn.Module,
    save_path: str,
    epoch: Optional[int] = None,
    metrics: Optional[dict] = None,
    optimizer: Optional[torch.optim.Optimizer] = None
):
    """
    Save model checkpoint.
    
    Args:
        model: Faster R-CNN model
        save_path: Path to save checkpoint
        epoch: Current epoch number
        metrics: Dictionary of metrics
        optimizer: Optimizer state (optional)
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
    }
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    torch.save(checkpoint, save_path)
    print(f"Saved checkpoint to {save_path}")


if __name__ == "__main__":
    # Test model creation
    print("Testing Faster R-CNN model creation...")
    
    # Create model
    model = create_fasterrcnn_model(
        num_classes=3,
        pretrained=True,
        trainable_backbone_layers=0,
        device='cpu'
    )
    
    # Test forward pass (evaluation mode)
    model.eval()
    
    dummy_images = [torch.randn(1, 256, 256) for _ in range(2)]
    
    with torch.no_grad():
        predictions = model(dummy_images)
    
    print(f"\nTest predictions:")
    print(f"Number of images: {len(predictions)}")
    print(f"Prediction keys: {predictions[0].keys()}")
    print(f"Number of boxes in first image: {len(predictions[0]['boxes'])}")
    
    print("\nModel test passed!")
