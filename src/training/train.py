"""
Training Script for STEM Enhancement Model
Includes:
- Multi-stage loss with proper targets
- Adam optimizer + CosineAnnealing scheduler
- Mixed precision (FP16) training
- Checkpointing (best + periodic)
- Early stopping
- Metrics tracking (PSNR, SSIM, SNR)
- Progress logging
"""

import os
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import json
from pathlib import Path
import time

# Import project modules
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.stem_enhancer import STEMEnhancementNet
from losses.multi_stage_loss import MultiStageLoss
from data.tem_dataset import create_dataloaders
from utils.metrics import MetricsTracker


class Trainer:
    """
    Trainer class for STEM Enhancement model
    
    Args:
        config: Training configuration dict
    """
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🚀 Initializing trainer...")
        print(f"   Device: {self.device}")
        print(f"   Mixed precision: {config['use_amp']}")
        
        # Create model
        self.model = STEMEnhancementNet(
            in_channels=1,
            out_channels=1,
            base_channels=config['base_channels'],
            num_sfin_blocks=config['num_sfin_blocks'],
            num_rhag_blocks=config['num_rhag_blocks'],
            window_size=config['window_size']
        ).to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"   Model parameters: {total_params:,}")
        
        # Create loss function
        self.criterion = MultiStageLoss(
            weights=config['loss_weights'],
            use_perceptual=config['use_perceptual'],
            use_frequency=config['use_frequency']
        )
        
        # Create optimizer
        self.optimizer = Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            betas=config['betas'],
            weight_decay=config['weight_decay']
        )
        
        # Create scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['epochs'],
            eta_min=config['min_lr']
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler() if config['use_amp'] else None
        
        # Create dataloaders
        self.train_loader, self.val_loader = create_dataloaders(
            root_dir=config['data_root'],
            batch_size=config['batch_size'],
            patch_size=config['patch_size'],
            num_workers=config['num_workers'],
            train_ratio=config['train_ratio'],
            seed=config['seed']
        )
        
        # Tracking variables
        self.current_epoch = 0
        self.best_val_psnr = 0.0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"✅ Trainer initialized!\n")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        epoch_loss = 0.0
        epoch_loss_breakdown = {
            'bottleneck': 0.0,
            'decoder': 0.0,
            'final': 0.0,
            'perceptual': 0.0,
            'frequency': 0.0
        }
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            input_img = batch['input'].to(self.device)
            target_clean = batch['target_clean'].to(self.device)
            target_sr = batch['target_sr'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.config['use_amp']:
                with autocast():
                    # Model forward
                    outputs = self.model(input_img, return_intermediate=True)
                    
                    # Prepare targets for multi-stage loss
                    targets = {
                        'bottleneck_target': target_clean,   # Will be downsampled in loss
                        'decoder_target': target_clean,       # Same size
                        'final_target': target_sr             # Super-resolution target
                    }
                    
                    # Compute loss
                    loss, loss_dict = self.criterion(outputs, targets)
                
                # Backward pass with scaler
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Model forward
                outputs = self.model(input_img, return_intermediate=True)
                
                # Prepare targets for multi-stage loss
                targets = {
                    'bottleneck_target': target_clean,   # Will be downsampled in loss
                    'decoder_target': target_clean,       # Same size
                    'final_target': target_sr             # Super-resolution target
                }
                
                # Compute loss
                loss, loss_dict = self.criterion(outputs, targets)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
            
            # Accumulate losses
            epoch_loss += loss.item()
            for key in epoch_loss_breakdown.keys():
                if key in loss_dict:
                    epoch_loss_breakdown[key] += loss_dict[key]
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
        
        # Average losses
        n_batches = len(self.train_loader)
        epoch_loss /= n_batches
        for key in epoch_loss_breakdown.keys():
            epoch_loss_breakdown[key] /= n_batches
        
        return epoch_loss, epoch_loss_breakdown
    
    @torch.no_grad()
    def validate(self):
        """Validate on validation set"""
        self.model.eval()
        val_loss = 0.0
        metrics_tracker = MetricsTracker()
        
        pbar = tqdm(self.val_loader, desc="Validation")
        
        for batch in pbar:
            # Move data to device
            input_img = batch['input'].to(self.device)
            target_clean = batch['target_clean'].to(self.device)
            target_sr = batch['target_sr'].to(self.device)
            
            # Forward pass
            if self.config['use_amp']:
                with autocast():
                    outputs = self.model(input_img, return_intermediate=True)
                    targets = {
                        'bottleneck_target': target_clean,
                        'decoder_target': target_clean,
                        'final_target': target_sr
                    }
                    loss, _ = self.criterion(outputs, targets)
            else:
                outputs = self.model(input_img, return_intermediate=True)
                targets = {
                    'bottleneck_target': target_clean,
                    'decoder_target': target_clean,
                    'final_target': target_sr
                }
                loss, _ = self.criterion(outputs, targets)
            
            val_loss += loss.item()
            
            # Update metrics (using final output vs SR target)
            pred = outputs['final']
            metrics_tracker.update(pred, target_sr, input_img)
        
        # Average loss
        val_loss /= len(self.val_loader)
        
        # Get metrics
        metrics = metrics_tracker.get_metrics()
        
        return val_loss, metrics
    
    def save_checkpoint(self, filename, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_psnr': self.best_val_psnr,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"   💾 Best model saved! (PSNR: {self.best_val_psnr:.2f} dB)")
    
    def load_checkpoint(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_psnr = checkpoint['best_val_psnr']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"✅ Checkpoint loaded from epoch {self.current_epoch}")
    
    def train(self):
        """Main training loop"""
        print(f"🏋️ Starting training for {self.config['epochs']} epochs...")
        print(f"   Early stopping patience: {self.config['patience']}")
        print(f"   Save checkpoint every: {self.config['save_every']} epochs\n")
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, self.config['epochs']):
            self.current_epoch = epoch
            
            # Train epoch
            train_loss, train_loss_breakdown = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            
            # Print epoch summary
            print(f"\n📊 Epoch {epoch+1}/{self.config['epochs']} Summary:")
            print(f"   Train Loss: {train_loss:.4f}")
            print(f"      └─ Bottleneck: {train_loss_breakdown['bottleneck']:.4f}")
            print(f"      └─ Decoder: {train_loss_breakdown['decoder']:.4f}")
            print(f"      └─ Final: {train_loss_breakdown['final']:.4f}")
            print(f"      └─ Perceptual: {train_loss_breakdown['perceptual']:.4f}")
            print(f"      └─ Frequency: {train_loss_breakdown['frequency']:.4f}")
            print(f"   Val Loss: {val_loss:.4f}")
            print(f"   Val Metrics:")
            print(f"      └─ PSNR: {val_metrics['psnr']:.2f} dB (target ≥33)")
            print(f"      └─ SSIM: {val_metrics['ssim']:.4f} (target ≥0.88)")
            print(f"      └─ SNR: {val_metrics['snr']:.2f} dB")
            print(f"      └─ SNR Improvement: {val_metrics['snr_improvement']:.2f} dB (target +5-12)")
            print(f"   Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Check if best model
            is_best = val_metrics['psnr'] > self.best_val_psnr
            if is_best:
                self.best_val_psnr = val_metrics['psnr']
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            
            # Save checkpoint
            if (epoch + 1) % self.config['save_every'] == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth")
            
            if is_best:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth", is_best=True)
            
            # Early stopping
            if self.epochs_without_improvement >= self.config['patience']:
                print(f"\n⏹️ Early stopping triggered after {epoch+1} epochs")
                print(f"   Best PSNR: {self.best_val_psnr:.2f} dB")
                break
            
            print()
        
        # Training finished
        elapsed_time = time.time() - start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        
        print(f"\n🎉 Training completed!")
        print(f"   Total time: {hours}h {minutes}m")
        print(f"   Best PSNR: {self.best_val_psnr:.2f} dB")
        print(f"   Best model saved at: {self.checkpoint_dir / 'best_model.pth'}")


def get_default_config():
    """Get default training configuration"""
    return {
        # Data
        'data_root': 'datasets/TEM-ImageNet-v1.3',
        'patch_size': 256,
        'batch_size': 2,
        'num_workers': 0,  # Set to 0 for Windows
        'train_ratio': 0.8,
        'seed': 42,
        
        # Model
        'base_channels': 64,
        'num_sfin_blocks': 2,
        'num_rhag_blocks': 3,
        'window_size': 8,
        
        # Loss
        'loss_weights': {
            'bottleneck': 0.2,
            'decoder': 0.3,
            'final': 0.3,
            'perceptual': 0.1,
            'frequency': 0.1
        },
        'use_perceptual': True,
        'use_frequency': True,
        
        # Optimizer
        'learning_rate': 1e-4,
        'betas': (0.9, 0.999),
        'weight_decay': 0.0,
        'min_lr': 1e-6,
        
        # Training
        'epochs': 100,
        'use_amp': True,  # Mixed precision
        'patience': 20,   # Early stopping
        'save_every': 10, # Save checkpoint every N epochs
        
        # Paths
        'checkpoint_dir': 'weights/checkpoints'
    }


if __name__ == "__main__":
    print("=" * 60)
    print("STEM Image Enhancement - Training Script")
    print("=" * 60)
    print()
    
    # Get configuration
    config = get_default_config()
    
    # Print configuration
    print("📋 Configuration:")
    for key, value in config.items():
        if isinstance(value, dict):
            print(f"   {key}:")
            for k, v in value.items():
                print(f"      {k}: {v}")
        else:
            print(f"   {key}: {value}")
    print()
    
    # Create trainer
    trainer = Trainer(config)
    
    # Start training
    trainer.train()
