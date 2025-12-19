"""
Detection module for defect detection in STEM images.
"""

from .faster_rcnn import create_fasterrcnn_model, FasterRCNNConfig
from .dataset import MoS2DetectionDataset, create_dataloaders
from .pipeline import DetectionPipeline, create_detection_pipeline
from .metrics import compute_map, DetectionMetrics

__all__ = [
    'create_fasterrcnn_model',
    'FasterRCNNConfig',
    'MoS2DetectionDataset',
    'create_dataloaders',
    'DetectionPipeline',
    'create_detection_pipeline',
    'compute_map',
    'DetectionMetrics',
]
