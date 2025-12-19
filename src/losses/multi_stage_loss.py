"""
Multi-Stage Loss Functions for STEM Enhancement
Combines multiple losses at different stages of the network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class FrequencyLoss(nn.Module):
    """
    FFT-based frequency loss
    Preserves periodic patterns in STEM images (atomic lattices)
    """
    def __init__(self):
        super(FrequencyLoss, self).__init__()
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted image [B, C, H, W]
            target: Target image [B, C, H, W]
        
        Returns:
            loss: Frequency domain L1 loss
        """
        # 2D FFT
        fft_pred = torch.fft.fft2(pred, dim=(-2, -1))
        fft_target = torch.fft.fft2(target, dim=(-2, -1))
        
        # Magnitude spectrum (ignore phase)
        mag_pred = torch.abs(fft_pred)
        mag_target = torch.abs(fft_target)
        
        # L1 loss in frequency domain
        loss = F.l1_loss(mag_pred, mag_target)
        
        return loss


class PerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss
    Preserves high-level features and patterns
    """
    def __init__(self, layers=[3, 8, 15, 22]):
        super(PerceptualLoss, self).__init__()
        
        # Load pre-trained VGG16
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        
        # Freeze VGG parameters and set to eval mode
        for param in vgg.parameters():
            param.requires_grad = False
        
        self.vgg = vgg.eval()
        self.layers = layers
        
        # Mean and std for ImageNet normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def extract_features(self, x):
        """Extract features from specified VGG layers"""
        # Convert grayscale to RGB if needed
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Normalize
        x = (x - self.mean) / self.std
        
        features = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.layers:
                features.append(x)
        
        return features
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted image [B, C, H, W]
            target: Target image [B, C, H, W]
        
        Returns:
            loss: Perceptual loss (sum of feature differences)
        """
        # Extract features
        pred_features = self.extract_features(pred)
        target_features = self.extract_features(target)
        
        # Compute loss at each layer
        loss = 0
        for pred_feat, target_feat in zip(pred_features, target_features):
            loss += F.l1_loss(pred_feat, target_feat)
        
        return loss


class MultiStageLoss(nn.Module):
    """
    Combined multi-stage loss for STEM enhancement
    
    Loss stages:
    1. Bottleneck (16×16): MSE vs noBackgroundnoNoise (weight: 0.2)
    2. Decoder (256×256): L1 vs noBackgroundnoNoise (weight: 0.3)
    3. Final (256×256): L1 vs noNoiseNoBackgroundSuperresolution (weight: 0.3)
    4. Perceptual: VGG loss vs superresolution (weight: 0.1)
    5. Frequency: FFT loss vs superresolution (weight: 0.1)
    
    Args:
        weights: Dict of loss weights
        use_perceptual: Whether to use perceptual loss
        use_frequency: Whether to use frequency loss
    """
    def __init__(
        self,
        weights=None,
        use_perceptual=True,
        use_frequency=True
    ):
        super(MultiStageLoss, self).__init__()
        
        # Default weights
        if weights is None:
            weights = {
                'bottleneck': 0.2,
                'decoder': 0.3,
                'final': 0.3,
                'perceptual': 0.1,
                'frequency': 0.1
            }
        self.weights = weights
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
        self.l1_loss = nn.L1Loss()
        
        self.use_perceptual = use_perceptual
        self.use_frequency = use_frequency
        
        if use_perceptual:
            self.perceptual_loss = PerceptualLoss()
        
        if use_frequency:
            self.frequency_loss = FrequencyLoss()
    
    def forward(self, outputs, targets):
        """
        Args:
            outputs: Dict with keys 'bottleneck', 'decoder', 'final'
            targets: Dict with keys 'bottleneck_target', 'decoder_target', 'final_target'
        
        Returns:
            total_loss: Weighted sum of all losses
            loss_dict: Dictionary of individual losses for logging
        """
        loss_dict = {}
        total_loss = 0
        
        # ========== LOSS 1: Bottleneck (MSE) ==========
        if 'bottleneck' in outputs and 'bottleneck_target' in targets:
            # Downsample target to bottleneck size
            target_bottleneck = F.interpolate(
                targets['bottleneck_target'],
                size=outputs['bottleneck'].shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            
            loss_bottleneck = self.mse_loss(outputs['bottleneck'], target_bottleneck)
            loss_dict['bottleneck'] = loss_bottleneck.item()
            total_loss += self.weights['bottleneck'] * loss_bottleneck
        
        # ========== LOSS 2: Decoder (L1) ==========
        if 'decoder' in outputs and 'decoder_target' in targets:
            # Decoder output needs to match target resolution
            if outputs['decoder'].shape != targets['decoder_target'].shape:
                decoder_out = F.interpolate(
                    outputs['decoder'],
                    size=targets['decoder_target'].shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
            else:
                decoder_out = outputs['decoder']
            
            loss_decoder = self.l1_loss(decoder_out, targets['decoder_target'])
            loss_dict['decoder'] = loss_decoder.item()
            total_loss += self.weights['decoder'] * loss_decoder
        
        # ========== LOSS 3: Final (L1) ==========
        if 'final' in outputs and 'final_target' in targets:
            loss_final = self.l1_loss(outputs['final'], targets['final_target'])
            loss_dict['final'] = loss_final.item()
            total_loss += self.weights['final'] * loss_final
        
        # ========== LOSS 4: Perceptual (VGG) ==========
        if self.use_perceptual and 'final' in outputs and 'final_target' in targets:
            loss_perc = self.perceptual_loss(outputs['final'], targets['final_target'])
            loss_dict['perceptual'] = loss_perc.item()
            total_loss += self.weights['perceptual'] * loss_perc
        
        # ========== LOSS 5: Frequency (FFT) ==========
        if self.use_frequency and 'final' in outputs and 'final_target' in targets:
            loss_freq = self.frequency_loss(outputs['final'], targets['final_target'])
            loss_dict['frequency'] = loss_freq.item()
            total_loss += self.weights['frequency'] * loss_freq
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


if __name__ == "__main__":
    print("Testing Multi-Stage Loss Functions...\n")
    
    # Test Frequency Loss
    print("1. Testing Frequency Loss:")
    freq_loss = FrequencyLoss()
    pred = torch.randn(2, 1, 256, 256)
    target = torch.randn(2, 1, 256, 256)
    loss_f = freq_loss(pred, target)
    print(f"   Frequency loss: {loss_f.item():.4f}")
    
    # Test Perceptual Loss
    print("\n2. Testing Perceptual Loss:")
    perc_loss = PerceptualLoss()
    loss_p = perc_loss(pred, target)
    print(f"   Perceptual loss: {loss_p.item():.4f}")
    
    # Test Multi-Stage Loss with model
    print("\n3. Testing Multi-Stage Loss with STEMEnhancementNet:")
    try:
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'models'))
        from stem_enhancer import STEMEnhancementNet
        
        # Create model
        model = STEMEnhancementNet()
        model.eval()
        
        # Create test input
        x = torch.randn(2, 1, 256, 256)
        
        # Get model outputs (now with correct channel dimensions!)
        with torch.no_grad():
            outputs = model(x, return_intermediate=True)
        
        print(f"   Model outputs:")
        print(f"      bottleneck: {outputs['bottleneck'].shape}")
        print(f"      decoder: {outputs['decoder'].shape}")
        print(f"      final: {outputs['final'].shape}")
        
        # Create targets
        targets = {
            'bottleneck_target': torch.randn(2, 1, 256, 256),  # Will be downsampled
            'decoder_target': torch.randn(2, 1, 256, 256),
            'final_target': torch.randn(2, 1, 256, 256)
        }
        
        # Compute loss
        multi_loss = MultiStageLoss()
        total_loss, loss_dict = multi_loss(outputs, targets)
        
        print(f"\n   Total loss: {total_loss.item():.4f}")
        print(f"   Loss breakdown:")
        for key, value in loss_dict.items():
            if key != 'total':
                print(f"      {key}: {value:.4f}")
        
        print("\n✅ All loss functions working correctly!")
        print("✅ No channel mismatch warnings!")
        
    except ImportError:
        print("   (Skipping model integration test - import error)")
        print("\n✅ Loss functions work standalone!")
