"""
RHAG Block - Residual Hybrid Attention Group
Adapted from HAT (Hybrid Attention Transformer) for STEM enhancement
Simplified for efficient training

Original paper: "HAT: Hybrid Attention Transformer for Image Restoration"
GitHub: https://github.com/XPixelGroup/HAT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ChannelAttention(nn.Module):
    """
    Channel Attention (SE-like module)
    Learns which feature channels are most important
    
    Args:
        num_feat: Number of feature channels
        squeeze_factor: Channel reduction ratio
    """
    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # Global average pooling
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: Input features [B, C, H, W]
        
        Returns:
            output: Channel-weighted features [B, C, H, W]
        """
        y = self.attention(x)
        return x * y


class CAB(nn.Module):
    """
    Channel Attention Block
    Combines convolution with channel attention
    
    Args:
        num_feat: Number of features
        compress_ratio: Compression ratio for convolutions
        squeeze_factor: Channel squeeze factor for attention
    """
    def __init__(self, num_feat, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor)
        )

    def forward(self, x):
        return self.cab(x)


class Mlp(nn.Module):
    """
    MLP (Feed-Forward Network)
    Used after attention layers
    
    Args:
        in_features: Input feature dimension
        hidden_features: Hidden layer dimension
        out_features: Output feature dimension
        act_layer: Activation function
        drop: Dropout rate
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, 
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    """
    Partition feature map into non-overlapping windows
    
    Args:
        x: Input features [B, H, W, C]
        window_size: Window size
    
    Returns:
        windows: Windowed features [num_windows*B, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Reverse window partition
    
    Args:
        windows: Windowed features [num_windows*B, window_size, window_size, C]
        window_size: Window size
        H: Height of feature map
        W: Width of feature map
    
    Returns:
        x: Original feature map [B, H, W, C]
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """
    Window-based Multi-head Self Attention
    Processes features within local windows
    
    Args:
        dim: Number of input channels
        window_size: Window size (tuple or int)
        num_heads: Number of attention heads
        qkv_bias: If True, add learnable bias to q, k, v
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # QKV projection
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        """
        Args:
            x: Input features [num_windows*B, N, C]
        
        Returns:
            output: Attention-processed features [num_windows*B, N, C]
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B_, num_heads, N, head_dim]

        # Scaled dot-product attention
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # [B_, num_heads, N, N]
        attn = F.softmax(attn, dim=-1)

        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


class HAB(nn.Module):
    """
    Hybrid Attention Block
    Combines window attention with channel attention
    
    Args:
        dim: Number of input channels
        num_heads: Number of attention heads
        window_size: Window size for local attention
        mlp_ratio: Ratio of MLP hidden dim to embedding dim
    """
    def __init__(self, dim, num_heads, window_size=8, mlp_ratio=4.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio

        # Layer normalization
        self.norm1 = nn.LayerNorm(dim)
        
        # Window-based self-attention
        self.attn = WindowAttention(
            dim, 
            window_size=(window_size, window_size), 
            num_heads=num_heads
        )

        # Channel Attention Block (CAB)
        self.conv_block = CAB(num_feat=dim)

        # MLP
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim)

    def forward(self, x):
        """
        Args:
            x: Input features [B, C, H, W]
        
        Returns:
            output: Processed features [B, C, H, W]
        """
        B, C, H, W = x.shape
        
        shortcut = x
        
        # Reshape for attention: [B, C, H, W] -> [B, H, W, C]
        x = x.permute(0, 2, 3, 1).contiguous()
        
        # Apply LayerNorm
        x = self.norm1(x)
        
        # Partition into windows
        x_windows = window_partition(x, self.window_size)  # [nW*B, window_size, window_size, C]
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # [nW*B, window_size*window_size, C]
        
        # Window attention
        attn_windows = self.attn(x_windows)  # [nW*B, window_size*window_size, C]
        
        # Merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        x = window_reverse(attn_windows, self.window_size, H, W)  # [B, H, W, C]
        
        # Reshape back: [B, H, W, C] -> [B, C, H, W]
        x = x.permute(0, 3, 1, 2).contiguous()
        
        # Residual connection
        x = shortcut + x
        
        # Channel attention
        conv_x = self.conv_block(x)
        x = x + conv_x
        
        # MLP with residual
        # Reshape for MLP
        shortcut = x
        x = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        x = x.view(B, H * W, C)  # [B, H*W, C]
        x = self.norm2(x)
        x = self.mlp(x)
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        x = shortcut + x
        
        return x


class RHAG(nn.Module):
    """
    Residual Hybrid Attention Group
    Stack of HAB blocks with residual connection
    
    Args:
        dim: Number of input channels
        num_heads: Number of attention heads
        num_blocks: Number of HAB blocks
        window_size: Window size for local attention
        mlp_ratio: MLP expansion ratio
    """
    def __init__(self, dim, num_heads=8, num_blocks=3, window_size=8, mlp_ratio=4.):
        super().__init__()
        
        # Stack of Hybrid Attention Blocks
        self.blocks = nn.ModuleList([
            HAB(dim, num_heads, window_size, mlp_ratio)
            for _ in range(num_blocks)
        ])
        
        # Residual connection with 1x1 conv
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x):
        """
        Args:
            x: Input features [B, C, H, W]
        
        Returns:
            output: Processed features [B, C, H, W]
        """
        shortcut = x
        
        # Process through HAB blocks
        for block in self.blocks:
            x = block(x)
        
        # Apply convolution and add residual
        x = self.conv(x) + shortcut
        
        return x


if __name__ == "__main__":
    # Test RHAG at bottleneck resolution
    print("Testing RHAG Block...")
    
    rhag = RHAG(dim=512, num_heads=8, num_blocks=3, window_size=8)
    x = torch.randn(2, 512, 16, 16)
    
    print(f"Input shape: {x.shape}")
    out = rhag(x)
    print(f"Output shape: {out.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in rhag.parameters())
    print(f"\n✅ RHAG block working!")
    print(f"Total parameters: {total_params:,}")
