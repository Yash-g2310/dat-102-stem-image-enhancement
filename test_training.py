"""
Quick test of training script (dry run)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from training.train import Trainer, get_default_config

# Get config and modify for quick test
config = get_default_config()
config['epochs'] = 1  # Just 1 epoch
config['batch_size'] = 1  # Smaller batch
config['use_amp'] = False  # Disable AMP for testing on CPU
config['num_workers'] = 0

print("🧪 Testing training script (dry run)...")
print(f"   This will run 1 mini epoch to verify everything works\n")

# Create trainer
trainer = Trainer(config)

# Run 1 training iteration
print("\n📝 Testing single training batch...")
batch = next(iter(trainer.train_loader))
input_img = batch['input'].to(trainer.device)
target_clean = batch['target_clean'].to(trainer.device)
target_sr = batch['target_sr'].to(trainer.device)

# Forward pass
outputs = trainer.model(input_img, return_intermediate=True)
targets = {
    'bottleneck_target': target_clean,
    'decoder_target': target_clean,
    'final_target': target_sr
}
loss, loss_dict = trainer.criterion(outputs, targets)

print(f"   Loss: {loss.item():.4f}")
print(f"   Loss breakdown: {loss_dict}")

# Backward pass
loss.backward()
trainer.optimizer.step()

print("\n✅ Training script dry run successful!")
print("   All components working together correctly")
