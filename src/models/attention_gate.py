"""
Attention Gate for Skip Connections
Filters encoder features using decoder context
Based on Attention U-Net paper

Paper: "Attention U-Net: Learning Where to Look for the Pancreas"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """
    Attention Gate for filtering skip connections
    Uses decoder features (gating signal) to filter encoder features
    
    Args:
        F_g: Number of channels in gating signal (from decoder)
        F_l: Number of channels in encoder features (skip connection)
        F_int: Number of intermediate channels
    """
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        
        # Transform gating signal (from decoder)
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # Transform encoder features (skip connection)
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        
        # Attention coefficient generation
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        Args:
            g: Gating signal from decoder [B, F_g, H, W]
            x: Encoder features (skip connection) [B, F_l, H, W]
        
        Returns:
            output: Attention-weighted encoder features [B, F_l, H, W]
        """
        # Get input sizes
        g_shape = g.shape
        x_shape = x.shape
        
        # If sizes don't match, resize gating signal to match encoder features
        if g_shape[2:] != x_shape[2:]:
            g = F.interpolate(g, size=x_shape[2:], mode='bilinear', align_corners=False)
        
        # Transform both inputs to intermediate dimension
        g1 = self.W_g(g)  # [B, F_int, H, W]
        x1 = self.W_x(x)  # [B, F_int, H, W]
        
        # Combine with ReLU activation
        psi = self.relu(g1 + x1)  # [B, F_int, H, W]
        
        # Generate attention coefficients
        psi = self.psi(psi)  # [B, 1, H, W]
        
        # Apply attention: element-wise multiplication
        output = x * psi  # [B, F_l, H, W]
        
        return output


class AttentionGateSimple(nn.Module):
    """
    Simplified Attention Gate
    Lighter version with fewer parameters
    
    Args:
        F_g: Channels in gating signal
        F_l: Channels in encoder features
    """
    def __init__(self, F_g, F_l):
        super(AttentionGateSimple, self).__init__()
        
        # Combine and generate attention
        self.attention = nn.Sequential(
            nn.Conv2d(F_g + F_l, F_l // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(F_l // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(F_l // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, g, x):
        """
        Args:
            g: Gating signal from decoder [B, F_g, H, W]
            x: Encoder features [B, F_l, H, W]
        
        Returns:
            output: Attention-weighted features [B, F_l, H, W]
        """
        # Resize gating signal if needed
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False)
        
        # Concatenate and generate attention
        combined = torch.cat([g, x], dim=1)  # [B, F_g+F_l, H, W]
        attention_map = self.attention(combined)  # [B, 1, H, W]
        
        # Apply attention
        output = x * attention_map
        
        return output


if __name__ == "__main__":
    print("Testing Attention Gates...")
    
    # Test standard attention gate
    print("\n1. Standard Attention Gate:")
    ag = AttentionGate(F_g=256, F_l=512, F_int=256)
    
    # Decoder feature (gating signal)
    g = torch.randn(2, 256, 32, 32)
    # Encoder feature (skip connection)
    x = torch.randn(2, 512, 32, 32)
    
    out = ag(g, x)
    print(f"   Gating signal: {g.shape}")
    print(f"   Encoder features: {x.shape}")
    print(f"   Output: {out.shape}")
    
    # Test with size mismatch
    print("\n2. Attention Gate with size mismatch:")
    g_small = torch.randn(2, 256, 16, 16)
    out2 = ag(g_small, x)
    print(f"   Gating signal: {g_small.shape}")
    print(f"   Encoder features: {x.shape}")
    print(f"   Output: {out2.shape}")
    
    # Test simplified version
    print("\n3. Simplified Attention Gate:")
    ag_simple = AttentionGateSimple(F_g=256, F_l=512)
    out3 = ag_simple(g, x)
    print(f"   Output: {out3.shape}")
    
    # Count parameters
    params_standard = sum(p.numel() for p in ag.parameters())
    params_simple = sum(p.numel() for p in ag_simple.parameters())
    
    print(f"\n✅ Attention Gates working!")
    print(f"Standard AG parameters: {params_standard:,}")
    print(f"Simplified AG parameters: {params_simple:,}")
