"""
Complete STEM Enhancement Model
U-Net architecture with SFIN blocks, RHAG bottleneck, and Attention Gates

Architecture:
- 4-level Encoder with SFIN blocks
- RHAG bottleneck (3 blocks)
- 4-level Decoder with SFIN blocks + Attention Gates
- Multi-stage outputs for multi-stage loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .sfin_block import SFINBlock
    from .rhag_block import RHAG
    from .attention_gate import AttentionGate
except ImportError:
    # For standalone testing
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from sfin_block import SFINBlock
    from rhag_block import RHAG
    from attention_gate import AttentionGate


class STEMEnhancementNet(nn.Module):
    """
    Complete STEM Image Enhancement Network
    
    Args:
        in_channels: Input image channels (1 for grayscale STEM)
        out_channels: Output image channels (1 for grayscale)
        base_channels: Base number of channels (64)
        num_sfin_blocks: Number of SFIN blocks per level (2)
        num_rhag_blocks: Number of RHAG blocks in bottleneck (3)
        window_size: Window size for RHAG attention (8)
    """
    def __init__(
        self, 
        in_channels=1, 
        out_channels=1, 
        base_channels=64,
        num_sfin_blocks=2,
        num_rhag_blocks=3,
        window_size=8
    ):
        super(STEMEnhancementNet, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Channel dimensions for each level
        self.channels = [
            base_channels,       # Level 1: 64
            base_channels * 2,   # Level 2: 128
            base_channels * 4,   # Level 3: 256
            base_channels * 8,   # Level 4: 512
        ]
        
        # ============ INPUT PROJECTION ============
        self.input_conv = nn.Conv2d(in_channels, self.channels[0], 3, 1, 1)
        
        # ============ ENCODER (4 levels) ============
        self.encoder1 = SFINBlock(self.channels[0], self.channels[0], num_sfin_blocks)
        self.down1 = nn.Conv2d(self.channels[0], self.channels[1], 3, stride=2, padding=1)
        
        self.encoder2 = SFINBlock(self.channels[1], self.channels[1], num_sfin_blocks)
        self.down2 = nn.Conv2d(self.channels[1], self.channels[2], 3, stride=2, padding=1)
        
        self.encoder3 = SFINBlock(self.channels[2], self.channels[2], num_sfin_blocks)
        self.down3 = nn.Conv2d(self.channels[2], self.channels[3], 3, stride=2, padding=1)
        
        self.encoder4 = SFINBlock(self.channels[3], self.channels[3], num_sfin_blocks)
        self.down4 = nn.Conv2d(self.channels[3], self.channels[3], 3, stride=2, padding=1)
        
        # ============ BOTTLENECK (RHAG) ============
        self.bottleneck = RHAG(
            dim=self.channels[3],
            num_heads=8,
            num_blocks=num_rhag_blocks,
            window_size=window_size
        )
        
        # ============ DECODER (4 levels) ============
        # Level 1: 16×16 -> 32×32
        self.up1 = nn.ConvTranspose2d(self.channels[3], self.channels[3], 4, stride=2, padding=1)
        self.ag1 = AttentionGate(F_g=self.channels[3], F_l=self.channels[3], F_int=self.channels[2])
        self.decoder1 = SFINBlock(self.channels[3] * 2, self.channels[3], num_sfin_blocks)
        
        # Level 2: 32×32 -> 64×64
        self.up2 = nn.ConvTranspose2d(self.channels[3], self.channels[2], 4, stride=2, padding=1)
        self.ag2 = AttentionGate(F_g=self.channels[2], F_l=self.channels[2], F_int=self.channels[1])
        self.decoder2 = SFINBlock(self.channels[2] * 2, self.channels[2], num_sfin_blocks)
        
        # Level 3: 64×64 -> 128×128
        self.up3 = nn.ConvTranspose2d(self.channels[2], self.channels[1], 4, stride=2, padding=1)
        self.ag3 = AttentionGate(F_g=self.channels[1], F_l=self.channels[1], F_int=self.channels[0])
        self.decoder3 = SFINBlock(self.channels[1] * 2, self.channels[1], num_sfin_blocks)
        
        # Level 4: 128×128 -> 256×256
        self.up4 = nn.ConvTranspose2d(self.channels[1], self.channels[0], 4, stride=2, padding=1)
        self.ag4 = AttentionGate(F_g=self.channels[0], F_l=self.channels[0], F_int=self.channels[0] // 2)
        self.decoder4 = SFINBlock(self.channels[0] * 2, self.channels[0], num_sfin_blocks)
        
        # ============ OUTPUT PROJECTION ============
        self.output_conv = nn.Conv2d(self.channels[0], out_channels, 3, 1, 1)
        
        # ============ MULTI-STAGE SUPERVISION PROJECTIONS ============
        # Project intermediate features to image space for multi-stage loss
        self.bottleneck_proj = nn.Conv2d(self.channels[3], out_channels, 1, 1, 0)  # 512 -> 1
        self.decoder_proj = nn.Conv2d(self.channels[0], out_channels, 1, 1, 0)     # 64 -> 1
        
    def forward(self, x, return_intermediate=False):
        """
        Forward pass
        
        Args:
            x: Input image [B, 1, H, W]
            return_intermediate: If True, return intermediate features for multi-stage loss
        
        Returns:
            If return_intermediate=False:
                output: Enhanced image [B, 1, H, W]
            If return_intermediate=True:
                Dict with keys: 'bottleneck', 'decoder', 'final'
        """
        # Input projection
        x = self.input_conv(x)
        
        # ========== ENCODER ==========
        # Level 1: 256×256
        enc1 = self.encoder1(x)                    # [B, 64, 256, 256]
        x = self.down1(enc1)                       # [B, 128, 128, 128]
        
        # Level 2: 128×128
        enc2 = self.encoder2(x)                    # [B, 128, 128, 128]
        x = self.down2(enc2)                       # [B, 256, 64, 64]
        
        # Level 3: 64×64
        enc3 = self.encoder3(x)                    # [B, 256, 64, 64]
        x = self.down3(enc3)                       # [B, 512, 32, 32]
        
        # Level 4: 32×32
        enc4 = self.encoder4(x)                    # [B, 512, 32, 32]
        x = self.down4(enc4)                       # [B, 512, 16, 16]
        
        # ========== BOTTLENECK (RHAG) ==========
        bottleneck_feat = self.bottleneck(x)       # [B, 512, 16, 16]
        
        # ========== DECODER ==========
        # Level 1: 16×16 -> 32×32
        x = self.up1(bottleneck_feat)              # [B, 512, 32, 32]
        enc4_gated = self.ag1(x, enc4)             # Apply attention gate
        x = torch.cat([x, enc4_gated], dim=1)      # [B, 1024, 32, 32]
        x = self.decoder1(x)                       # [B, 512, 32, 32]
        
        # Level 2: 32×32 -> 64×64
        x = self.up2(x)                            # [B, 256, 64, 64]
        enc3_gated = self.ag2(x, enc3)             # Apply attention gate
        x = torch.cat([x, enc3_gated], dim=1)      # [B, 512, 64, 64]
        x = self.decoder2(x)                       # [B, 256, 64, 64]
        
        # Level 3: 64×64 -> 128×128
        x = self.up3(x)                            # [B, 128, 128, 128]
        enc2_gated = self.ag3(x, enc2)             # Apply attention gate
        x = torch.cat([x, enc2_gated], dim=1)      # [B, 256, 128, 128]
        x = self.decoder3(x)                       # [B, 128, 128, 128]
        
        # Level 4: 128×128 -> 256×256
        x = self.up4(x)                            # [B, 64, 256, 256]
        enc1_gated = self.ag4(x, enc1)             # Apply attention gate
        x = torch.cat([x, enc1_gated], dim=1)      # [B, 128, 256, 256]
        decoder_feat = self.decoder4(x)            # [B, 64, 256, 256]
        
        # ========== OUTPUT ==========
        output = self.output_conv(decoder_feat)    # [B, 1, 256, 256]
        
        if return_intermediate:
            # Project intermediate features to image space for multi-stage supervision
            bottleneck_img = self.bottleneck_proj(bottleneck_feat)  # [B, 1, 16, 16]
            decoder_img = self.decoder_proj(decoder_feat)            # [B, 1, 256, 256]
            
            return {
                'bottleneck': bottleneck_img,    # Projected to image space
                'decoder': decoder_img,          # Projected to image space
                'final': output                  # Already in image space
            }
        else:
            return output


if __name__ == "__main__":
    print("Testing Complete STEM Enhancement Network...\n")
    
    # Create model
    model = STEMEnhancementNet(
        in_channels=1,
        out_channels=1,
        base_channels=64,
        num_sfin_blocks=2,
        num_rhag_blocks=3
    )
    
    # Test input
    x = torch.randn(2, 1, 256, 256)
    print(f"Input shape: {x.shape}")
    
    # Forward pass without intermediate outputs
    print("\n1. Standard forward pass:")
    output = model(x, return_intermediate=False)
    print(f"   Output shape: {output.shape}")
    
    # Forward pass with intermediate outputs
    print("\n2. Forward pass with intermediate features:")
    outputs = model(x, return_intermediate=True)
    print(f"   Bottleneck: {outputs['bottleneck'].shape}")
    print(f"   Decoder: {outputs['decoder'].shape}")
    print(f"   Final: {outputs['final'].shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n✅ Model working successfully!")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB (FP32)")
