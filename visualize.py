#!/usr/bin/env python3
"""
Visualization script for ResNet reproduction study.
Generates plots comparing training/validation curves for ResNet vs PlainNet.
"""

import os
import json
import argparse
import matplotlib.pyplot as plt
import numpy as np


def load_history(checkpoint_dir, model_type):
    """
    Load training history from JSON file.

    Args:
        checkpoint_dir: Directory containing checkpoints
        model_type: 'resnet' or 'plain'

    Returns:
        Dictionary containing training history
    """
    history_path = os.path.join(checkpoint_dir, model_type, 'history.json')

    if not os.path.exists(history_path):
        raise FileNotFoundError(f"History file not found: {history_path}")

    with open(history_path, 'r') as f:
        history = json.load(f)

    return history


def plot_error_curves(histories, save_path='./results/error_curves.png'):
    """
    Plot training and validation error curves for comparison.

    Args:
        histories: Dictionary with model types as keys and history dicts as values
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'resnet': '#2196F3', 'plain': '#F44336'}
    labels = {'resnet': 'ResNet-20', 'plain': 'Plain-20'}

    # Plot training error
    for model_type, history in histories.items():
        epochs = range(1, len(history['train_error']) + 1)
        ax1.plot(epochs, history['train_error'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2)

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Error (%)', fontsize=12)
    ax1.set_title('Training Error vs Epoch', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot validation error
    for model_type, history in histories.items():
        epochs = range(1, len(history['val_error']) + 1)
        ax2.plot(epochs, history['val_error'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2)

    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Error (%)', fontsize=12)
    ax2.set_title('Validation Error vs Epoch', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Error curves saved to: {save_path}")

    plt.close()


def plot_loss_curves(histories, save_path='./results/loss_curves.png'):
    """
    Plot training and validation loss curves for comparison.

    Args:
        histories: Dictionary with model types as keys and history dicts as values
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'resnet': '#2196F3', 'plain': '#F44336'}
    labels = {'resnet': 'ResNet-20', 'plain': 'Plain-20'}

    # Plot training loss
    for model_type, history in histories.items():
        epochs = range(1, len(history['train_loss']) + 1)
        ax1.plot(epochs, history['train_loss'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2)

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss vs Epoch', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot validation loss
    for model_type, history in histories.items():
        epochs = range(1, len(history['val_loss']) + 1)
        ax2.plot(epochs, history['val_loss'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2)

    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss vs Epoch', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Loss curves saved to: {save_path}")

    plt.close()


def generate_summary_table(histories, save_path='./results/summary.txt'):
    """
    Generate a summary table of final results.

    Args:
        histories: Dictionary with model types as keys and history dicts as values
        save_path: Path to save the summary
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("ResNet Reproduction Study - Results Summary\n")
        f.write("="*70 + "\n\n")

        for model_type, history in histories.items():
            f.write(f"{model_type.upper()}-20:\n")
            f.write(f"  Training epochs: {len(history['train_error'])}\n")

            # Final errors
            final_train_error = history['train_error'][-1]
            final_val_error = history['val_error'][-1]
            f.write(f"  Final training error: {final_train_error:.2f}%\n")
            f.write(f"  Final validation error: {final_val_error:.2f}%\n")

            # Best validation error
            best_val_error = min(history['val_error'])
            best_epoch = history['val_error'].index(best_val_error) + 1
            f.write(f"  Best validation error: {best_val_error:.2f}% "
                   f"(epoch {best_epoch})\n")

            # Final losses
            final_train_loss = history['train_loss'][-1]
            final_val_loss = history['val_loss'][-1]
            f.write(f"  Final training loss: {final_train_loss:.4f}\n")
            f.write(f"  Final validation loss: {final_val_loss:.4f}\n")

            f.write("\n")

        # Comparison
        if 'resnet' in histories and 'plain' in histories:
            resnet_best = min(histories['resnet']['val_error'])
            plain_best = min(histories['plain']['val_error'])
            improvement = plain_best - resnet_best

            f.write("="*70 + "\n")
            f.write("Comparison:\n")
            f.write(f"  PlainNet-20 best validation error: {plain_best:.2f}%\n")
            f.write(f"  ResNet-20 best validation error: {resnet_best:.2f}%\n")
            f.write(f"  Improvement: {improvement:.2f}% "
                   f"({improvement/plain_best*100:.1f}% relative)\n")
            f.write("="*70 + "\n")

    print(f"Summary saved to: {save_path}")

    # Also print to console
    with open(save_path, 'r') as f:
        print("\n" + f.read())


def plot_combined_comparison(histories,
                             save_path='./results/combined_comparison.png'):
    """
    Create a comprehensive comparison plot with all metrics.

    Args:
        histories: Dictionary with model types as keys and history dicts as values
        save_path: Path to save the plot
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    colors = {'resnet': '#2196F3', 'plain': '#F44336'}
    labels = {'resnet': 'ResNet-20', 'plain': 'Plain-20'}

    # Plot 1: Training Error
    ax1 = fig.add_subplot(gs[0, 0])
    for model_type, history in histories.items():
        epochs = range(1, len(history['train_error']) + 1)
        ax1.plot(epochs, history['train_error'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2, alpha=0.8)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Training Error (%)', fontsize=11)
    ax1.set_title('Training Error', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Validation Error
    ax2 = fig.add_subplot(gs[0, 1])
    for model_type, history in histories.items():
        epochs = range(1, len(history['val_error']) + 1)
        ax2.plot(epochs, history['val_error'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2, alpha=0.8)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Validation Error (%)', fontsize=11)
    ax2.set_title('Validation Error', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Training Loss
    ax3 = fig.add_subplot(gs[1, 0])
    for model_type, history in histories.items():
        epochs = range(1, len(history['train_loss']) + 1)
        ax3.plot(epochs, history['train_loss'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2, alpha=0.8)
    ax3.set_xlabel('Epoch', fontsize=11)
    ax3.set_ylabel('Training Loss', fontsize=11)
    ax3.set_title('Training Loss', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    # Plot 4: Validation Loss
    ax4 = fig.add_subplot(gs[1, 1])
    for model_type, history in histories.items():
        epochs = range(1, len(history['val_loss']) + 1)
        ax4.plot(epochs, history['val_loss'],
                color=colors[model_type],
                label=labels[model_type],
                linewidth=2, alpha=0.8)
    ax4.set_xlabel('Epoch', fontsize=11)
    ax4.set_ylabel('Validation Loss', fontsize=11)
    ax4.set_title('Validation Loss', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)

    # Main title
    fig.suptitle('ResNet-20 vs Plain-20 on CIFAR-10',
                fontsize=16, fontweight='bold', y=0.98)

    # Save plot
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Combined comparison plot saved to: {save_path}")

    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize results from ResNet reproduction study'
    )
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                       help='Directory containing checkpoints')
    parser.add_argument('--results-dir', type=str, default='./results',
                       help='Directory to save result plots')
    parser.add_argument('--models', type=str, nargs='+',
                       default=['plain', 'resnet'],
                       choices=['plain', 'resnet'],
                       help='Models to visualize')

    args = parser.parse_args()

    print("\n" + "="*70)
    print("Generating visualizations...")
    print("="*70 + "\n")

    # Load histories
    histories = {}
    for model_type in args.models:
        try:
            history = load_history(args.checkpoint_dir, model_type)
            histories[model_type] = history
            print(f"Loaded history for {model_type.upper()}-20")
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            print(f"Skipping {model_type.upper()}-20")

    if not histories:
        print("\nError: No histories found. Please train models first.")
        return

    print()

    # Generate plots
    error_path = os.path.join(args.results_dir, 'error_curves.png')
    plot_error_curves(histories, error_path)

    loss_path = os.path.join(args.results_dir, 'loss_curves.png')
    plot_loss_curves(histories, loss_path)

    combined_path = os.path.join(args.results_dir, 'combined_comparison.png')
    plot_combined_comparison(histories, combined_path)

    # Generate summary
    summary_path = os.path.join(args.results_dir, 'summary.txt')
    generate_summary_table(histories, summary_path)

    print("\n" + "="*70)
    print("Visualization complete!")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
