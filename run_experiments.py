#!/usr/bin/env python3
"""
Experiment runner for ResNet reproduction study.
Trains both ResNet and PlainNet models and compares results.
"""

import os
import argparse
import subprocess
import sys


def run_training(model_type, epochs=200, batch_size=128, lr=0.1,
                checkpoint_dir='./checkpoints', data_dir='./data',
                device='cuda'):
    """
    Run training for a specific model type.

    Args:
        model_type: 'resnet' or 'plain'
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Initial learning rate
        checkpoint_dir: Directory to save checkpoints
        data_dir: Directory for CIFAR-10 data
        device: Device to use ('cuda' or 'cpu')
    """
    print(f"\n{'='*70}")
    print(f"Starting training for {model_type.upper()}-20")
    print(f"{'='*70}\n")

    cmd = [
        sys.executable, 'train.py',
        '--model', model_type,
        '--epochs', str(epochs),
        '--batch-size', str(batch_size),
        '--lr', str(lr),
        '--checkpoint-dir', checkpoint_dir,
        '--data-dir', data_dir,
        '--device', device
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"\n{model_type.upper()}-20 training completed successfully!\n")
    except subprocess.CalledProcessError as e:
        print(f"\nError during {model_type.upper()}-20 training: {e}\n")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Run reproduction experiments for ResNet paper'
    )
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.1,
                       help='Initial learning rate')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Directory for CIFAR-10 data')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use for training')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['plain', 'resnet'],
                       choices=['plain', 'resnet'],
                       help='Models to train')

    args = parser.parse_args()

    print("\n" + "="*70)
    print("ResNet Reproduction Experiment")
    print("="*70)
    print("\nExperiment Configuration:")
    print(f"  Models: {', '.join([m.upper() for m in args.models])}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Device: {args.device}")
    print(f"  Checkpoint directory: {args.checkpoint_dir}")
    print(f"  Data directory: {args.data_dir}")
    print("="*70 + "\n")

    # Train each model
    for model_type in args.models:
        run_training(
            model_type=model_type,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            checkpoint_dir=args.checkpoint_dir,
            data_dir=args.data_dir,
            device=args.device
        )

    print("\n" + "="*70)
    print("All experiments completed!")
    print("="*70)
    print("\nNext steps:")
    print("  1. Run 'python visualize.py' to generate comparison plots")
    print("  2. Check the results in the './results' directory")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
