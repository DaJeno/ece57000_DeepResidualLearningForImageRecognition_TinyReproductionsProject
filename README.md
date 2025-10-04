# ResNet Reproduction Study: Vanquishing the Degradation Problem

**Track 1: TinyReproductions** - ECE 57000 Course Project

## Overview

This project reproduces the core finding of the ResNet paper (He et al., 2016): that deep residual
networks with skip connections overcome the "degradation" problem where deeper plain networks exhibit
higher training and validation error than their shallower counterparts.

**Paper:** He, K., Zhang, X., Ren, S, & Sun, J. (2016).
[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR.

## Project Structure

```
Project/
├── models.py              # Neural network architectures (ResNet-20, Plain-20)
├── train.py               # Training script with data loading and training loop
├── run_experiments.py     # Experiment runner to train both models
├── visualize.py           # Visualization script for generating comparison plots
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── data/                  # CIFAR-10 dataset (auto-downloaded)
├── checkpoints/           # Model checkpoints and training histories
│   ├── resnet/
│   │   ├── best_model.pth
│   │   ├── checkpoint_epoch_*.pth
│   │   └── history.json
│   └── plain/
│       ├── best_model.pth
│       ├── checkpoint_epoch_*.pth
│       └── history.json
└── results/               # Visualization outputs
    ├── error_curves.png
    ├── loss_curves.png
    ├── combined_comparison.png
    └── summary.txt
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
- PyTorch (with CUDA support recommended)
- torchvision
- matplotlib
- numpy

### 2. Verify Installation

Test that the models can be created:

```bash
python models.py
```

Expected output:
```
ResNet20 parameters: 272,474
PlainNet20 parameters: 272,474
ResNet output shape: torch.Size([2, 10])
Plain output shape: torch.Size([2, 10])
```

## Running the Experiments

### Quick Start: Run All Experiments

To train both ResNet-20 and Plain-20 models with default settings (200 epochs):

```bash
python run_experiments.py
```

This will:
1. Download CIFAR-10 dataset automatically (if not already present)
2. Train Plain-20 network
3. Train ResNet-20 network
4. Save checkpoints and training histories

**Training time:** Approximately 2-3 hours per model on a single GPU (NVIDIA GTX 1080 or better)

### Training Individual Models

To train only a specific model:

```bash
# Train ResNet-20 only
python train.py --model resnet

# Train Plain-20 only
python train.py --model plain
```

### Training Options

```bash
python train.py --help
```

Key options:
- `--model {resnet,plain}`: Model type to train
- `--epochs N`: Number of training epochs (default: 200)
- `--batch-size N`: Batch size (default: 128)
- `--lr LR`: Initial learning rate (default: 0.1)
- `--device {cuda,cpu}`: Device to use (default: cuda)
- `--checkpoint-dir DIR`: Directory to save checkpoints (default: ./checkpoints)
- `--data-dir DIR`: Directory for CIFAR-10 data (default: ./data)

### Example: Quick Test Run

For a quick test with fewer epochs:

```bash
python train.py --model resnet --epochs 10 --batch-size 64
```

## Generating Visualizations

After training both models, generate comparison plots:

```bash
python visualize.py
```

This creates:
- `results/error_curves.png`: Training and validation error curves
- `results/loss_curves.png`: Training and validation loss curves
- `results/combined_comparison.png`: Comprehensive 4-panel comparison
- `results/summary.txt`: Text summary of final results

### Visualization Options

```bash
python visualize.py --checkpoint-dir ./checkpoints --results-dir ./results
```

## Code Attribution

### Written from scratch by the author:
- `models.py`: Lines 1-237 (all)
- `train.py`: Lines 1-367 (all)
- `run_experiments.py`: Lines 1-101 (all)
- `visualize.py`: Lines 1-384 (all)
- `README.md`: This entire file

### Adapted from existing code:
- None. All code was implemented from scratch based on the ResNet paper and standard PyTorch practices.

### External dependencies:
- PyTorch and torchvision for deep learning framework
- CIFAR-10 dataset (downloaded automatically via torchvision)
- Matplotlib for visualization

## Expected Results

### Success Criteria

**Good reproduction:** Deep plain network shows higher error than ResNet-20, with curves visually
similar to the original paper's Figure 4.

**Expected performance on CIFAR-10:**
- Plain-20 validation error: ~9-11%
- ResNet-20 validation error: ~7-9%
- Improvement: ~2-3% absolute error reduction

### Interpreting Results

The key finding to reproduce is the **degradation phenomenon**:
1. Plain-20 should show difficulty optimizing, with higher training error
2. ResNet-20 should train more easily and achieve lower errors
3. The gap demonstrates that skip connections enable effective deep network training

## Training Details

### Model Architecture

Both models have 20 convolutional layers:
- 1 initial 3×3 conv layer (16 filters)
- 3 stages with 3 blocks each (16, 32, 64 filters)
- Global average pooling
- Fully connected layer

**Only difference:** ResNet-20 includes skip connections; Plain-20 does not.

### Training Hyperparameters

- **Optimizer:** SGD with momentum (0.9)
- **Initial learning rate:** 0.1
- **Learning rate schedule:** Divide by 10 at epochs 80, 120, 160
- **Weight decay:** 1e-4
- **Batch size:** 128
- **Total epochs:** 200

### Data Augmentation

Training:
- Random crop (32×32 with padding 4)
- Random horizontal flip
- Normalization (CIFAR-10 mean/std)

Validation:
- Normalization only

## Hardware Requirements

### Minimum:
- CPU: Any modern multi-core processor
- RAM: 8 GB
- Disk: 2 GB for dataset and checkpoints
- Time: ~24 hours per model on CPU

### Recommended:
- GPU: NVIDIA GPU with 4+ GB VRAM (GTX 1050 Ti or better)
- RAM: 16 GB
- Disk: 5 GB (for multiple checkpoints)
- Time: ~2-3 hours per model on GPU

### Running on CPU

To run on CPU if no GPU is available:

```bash
python train.py --model resnet --device cpu
```

**Note:** Training will be significantly slower on CPU.

## Troubleshooting

### Out of Memory Error

Reduce batch size:
```bash
python train.py --model resnet --batch-size 64
```

### CUDA Out of Memory

```bash
# Use smaller batch size
python train.py --model resnet --batch-size 64

# Or use CPU
python train.py --model resnet --device cpu
```

### Dataset Download Issues

If automatic download fails, manually download CIFAR-10:
```bash
mkdir -p data
# Download from https://www.cs.toronto.edu/~kriz/cifar.html
```

## Project Deliverables

This project follows the Track 1 (TinyReproductions) requirements:

1. **Code:** All implementation files in this directory
2. **Report:** See separate PDF document
3. **Demo Video:** See separate video file
4. **Poster:** See separate PDF document

## References

1. He, K., Zhang, X., Ren, S, & Sun, J. (2016). Deep Residual Learning for Image Recognition.
   In CVPR. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)

2. Simonyan, K., & Zisserman, A. (2014). Very Deep Convolutional Networks for Large-Scale
   Image Recognition. In ICLR. [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)

3. Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images.
   Technical report, University of Toronto.

## License

This code is provided for educational purposes as part of ECE 57000 coursework at Purdue University.

## Contact

For questions about this implementation, please refer to the course project guidelines or contact
the course staff.

---

**Last updated:** 2025-10-01
