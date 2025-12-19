import torch
print(f'PyTorch Version: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU Count: {torch.cuda.device_count()}')
    print(f'GPU Device: {torch.cuda.get_device_name(0)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB')
else:
    print('No GPU detected. Using CPU.')
    print('\nTo enable GPU:')
    print('1. Install CUDA-enabled PyTorch:')
    print('   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118')
    print('2. Ensure NVIDIA drivers are installed')
    print('3. Restart Python/Jupyter')
