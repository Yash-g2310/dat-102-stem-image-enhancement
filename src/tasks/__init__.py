"""
Downstream tasks module for STEM enhancement pipeline.

This module contains implementations for:
- Task 1: Atomic column segmentation (AtomSegNet)
- Task 2: Defect detection (Faster R-CNN on MoS2)
"""

from . import segmentation
from . import detection

__all__ = ['segmentation', 'detection']
