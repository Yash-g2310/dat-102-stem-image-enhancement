"""
SFIN Block - Spatial-Frequency Interactive Network
Adapted from official SFIN repo (CVPR 2025) for multi-resolution U-Net

Original paper: "Noise Calibration and Spatial-Frequency Interactive Network 
for STEM Image Enhancement"
GitHub: https://github.com/HeasonLee/SFIN
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierUnit(nn.Module):
    """
    Fourier Unit: Processes features in frequency domain
    Uses FFT to capture periodic patterns in STEM images (atomic lattices)
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
    """
    def __init__(self, in_channels, out_channels):
        super(FourierUnit, self).__init__()
        # Convolution in frequency domain (with spatial coordinates)
        self.conv_layer = nn.Conv2d(
            in_channels=in_channels * 2 + 2,  # real + imag + 2 coord channels
            out_channels=out_channels * 2,     # real + imag
            kernel_size=1, 
            stride=1, 
            padding=0, 
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            output: Frequency-processed tensor [B, C, H, W]
        """
        batch = x.shape[0]
        fft_dim = (-2, -1)
        
        # Apply 2D FFT
        ffted = torch.fft.rfftn(x, dim=fft_dim, norm='ortho')
        
        # Split into real and imaginary parts
        ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
        ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()  # [B, C, 2, H, W/2+1]
        ffted = ffted.view((batch, -1,) + ffted.size()[3:])
        
        height, width = ffted.shape[-2:]
        
        # Add normalized spatial coordinates (helps network understand position)
        coords_vert = torch.linspace(0, 1, height)[None, None, :, None].expand(
            batch, 1, height, width
        ).to(ffted)
        coords_hor = torch.linspace(0, 1, width)[None, None, None, :].expand(
            batch, 1, height, width
        ).to(ffted)
        
        # Concatenate: [frequency components, vertical coords, horizontal coords]
        ffted = torch.cat((coords_vert, coords_hor, ffted), dim=1)
        
        # Process in frequency domain
        ffted = self.conv_layer(ffted)  # [B, C*2, H, W/2+1]
        ffted = self.relu(self.bn(ffted))
        
        # Reshape back to complex
        ffted = ffted.view((batch, -1, 2,) + ffted.size()[2:]).permute(
            0, 1, 3, 4, 2
        ).contiguous()  # [B, C, H, W/2+1, 2]
        ffted = torch.complex(ffted[..., 0], ffted[..., 1])
        
        # Inverse FFT to spatial domain
        ifft_shape_slice = x.shape[-2:]
        output = torch.fft.irfftn(ffted, s=ifft_shape_slice, dim=fft_dim, norm='ortho')
        
        return output


class SpectralTransform(nn.Module):
    """
    Spectral Transform: Combines spatial and frequency processing
    
    Args:
        channels: Number of channels to process
    """
    def __init__(self, channels):
        super(SpectralTransform, self).__init__()
        self.conv1 = nn.Conv2d(channels // 2, channels // 2, 3, 1, 1)
        self.fu = FourierUnit(channels // 2, channels // 2)
        self.conv2 = nn.Conv2d(channels, channels // 2, 3, 1, 1)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, C/2, H, W]
        
        Returns:
            output: Spectrally transformed tensor [B, C/2, H, W]
        """
        x1 = self.conv1(x)
        x2 = self.fu(x1)
        x = self.conv2(torch.cat([x, x2], dim=1))
        return x


class FFC(nn.Module):
    """
    Fast Fourier Convolution: Splits into local (spatial) and global (frequency) branches
    
    Args:
        channels: Total number of channels (split into local/global)
    """
    def __init__(self, channels):
        super(FFC, self).__init__()
        # Local-to-local (spatial convolution)
        self.convl2l = nn.Conv2d(channels // 2, channels // 2, 3, 1, 1)
        # Local-to-global (spatial to frequency)
        self.convl2g = nn.Conv2d(channels // 2, channels // 2, 3, 1, 1)
        # Global-to-local (frequency to spatial)
        self.convg2l = nn.Conv2d(channels // 2, channels // 2, 3, 1, 1)
        # Global-to-global (frequency processing)
        self.convg2g = SpectralTransform(channels)

    def forward(self, x):
        """
        Args:
            x: Tuple of (local_features, global_features) or single tensor
        
        Returns:
            (out_local, out_global): Tuple of processed local and global features
        """
        if type(x) is tuple:
            x_l, x_g = x
        else:
            x_l, x_g = x, 0
        
        # Process local branch
        out_xl = self.convl2l(x_l) + self.convg2l(x_g)
        
        # Process global (frequency) branch
        out_xg = self.convl2g(x_l) + self.convg2g(x_g)
        
        return out_xl, out_xg


class SFIB(nn.Module):
    """
    Spatial-Frequency Interactive Block
    Core building block that processes spatial and frequency info separately
    
    Args:
        channels: Number of channels
    """
    def __init__(self, channels):
        super(SFIB, self).__init__()
        self.ffc = FFC(channels)
        self.bn_l = nn.BatchNorm2d(channels // 2)
        self.bn_g = nn.BatchNorm2d(channels // 2)
        self.act_l = nn.ReLU(inplace=True)
        self.act_g = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        Args:
            x: Tuple of (local, global) or single tensor
        
        Returns:
            (local, global): Tuple of activated features
        """
        x_l, x_g = self.ffc(x)
        x_l = self.act_l(self.bn_l(x_l))
        x_g = self.act_g(self.bn_g(x_g))
        return x_l, x_g


class SFINResBlock(nn.Module):
    """
    SFIN Residual Block with spatial-frequency interaction
    Used in encoder/decoder of U-Net
    
    Args:
        channels: Number of channels
    """
    def __init__(self, channels):
        super(SFINResBlock, self).__init__()
        self.conv1 = SFIB(channels)
        self.conv2 = SFIB(channels)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            output: Residual-added output [B, C, H, W]
        """
        # Split into local and global branches
        x_l, x_g = torch.split(x, (x.shape[1] // 2, x.shape[1] // 2), dim=1)
        
        # Store for residual
        id_l, id_g = x_l, x_g
        
        # Two SFIB blocks
        x_l, x_g = self.conv1((x_l, x_g))
        x_l, x_g = self.conv2((x_l, x_g))
        
        # Residual connection
        x_l, x_g = id_l + x_l, id_g + x_g
        
        # Concatenate back
        out = torch.cat((x_l, x_g), dim=1)
        
        return out


class SFINBlock(nn.Module):
    """
    Complete SFIN Block for U-Net
    Processes features with spatial-frequency interaction
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        num_blocks: Number of residual blocks
    """
    def __init__(self, in_channels, out_channels, num_blocks=2):
        super(SFINBlock, self).__init__()
        
        # Input projection
        self.input_conv = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        
        # Stacked SFIN residual blocks
        blocks = []
        for _ in range(num_blocks):
            blocks.append(SFINResBlock(out_channels))
        self.blocks = nn.Sequential(*blocks)
        
        # Output projection
        self.output_conv = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

    def forward(self, x):
        """
        Args:
            x: Input tensor [B, C_in, H, W]
        
        Returns:
            output: Processed tensor [B, C_out, H, W]
        """
        x = self.input_conv(x)
        shortcut = x
        x = self.blocks(x)
        x = x + shortcut  # Global residual
        x = self.output_conv(x)
        return x


if __name__ == "__main__":
    # Test SFIN block at different resolutions
    print("Testing SFIN Block at multiple resolutions...")
    
    # Test at 256x256
    sfin_256 = SFINBlock(64, 128, num_blocks=2)
    x_256 = torch.randn(2, 64, 256, 256)
    out_256 = sfin_256(x_256)
    print(f"✓ 256×256: Input {x_256.shape} → Output {out_256.shape}")
    
    # Test at 128x128
    sfin_128 = SFINBlock(128, 256, num_blocks=2)
    x_128 = torch.randn(2, 128, 128, 128)
    out_128 = sfin_128(x_128)
    print(f"✓ 128×128: Input {x_128.shape} → Output {out_128.shape}")
    
    # Test at 16x16 (bottleneck)
    sfin_16 = SFINBlock(512, 512, num_blocks=2)
    x_16 = torch.randn(2, 512, 16, 16)
    out_16 = sfin_16(x_16)
    print(f"✓ 16×16: Input {x_16.shape} → Output {out_16.shape}")
    
    print("\n✅ SFIN blocks work at all resolutions!")
