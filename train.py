"""
Training script for ResNet reproduction study.
Handles data loading, augmentation, training loop, and validation.
"""

import os
import time
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from models import create_model, count_parameters


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_cifar10_dataloaders(data_dir='./data', batch_size=128,
                            num_workers=2):
    """
    Create CIFAR-10 data loaders with standard augmentation.

    Args:
        data_dir: Directory to store/load CIFAR-10 data
        batch_size: Batch size for training and validation
        num_workers: Number of worker processes for data loading

    Returns:
        train_loader, val_loader
    """
    # Data augmentation and normalization for training
    # Mean and std from CIFAR-10 dataset
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Load datasets
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True,
        transform=train_transform
    )

    val_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=val_transform
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()

    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    end = time.time()

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        # Measure data loading time
        data_time.update(time.time() - end)

        inputs, targets = inputs.to(device), targets.to(device)

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Compute accuracy
        _, predicted = outputs.max(1)
        correct = predicted.eq(targets).sum().item()
        accuracy = 100. * correct / targets.size(0)

        # Update metrics
        losses.update(loss.item(), inputs.size(0))
        top1.update(accuracy, inputs.size(0))

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # Print progress
        if batch_idx % 50 == 0:
            print(f'Epoch: [{epoch}][{batch_idx}/{len(train_loader)}] | '
                  f'Time {batch_time.avg:.3f}s | '
                  f'Data {data_time.avg:.3f}s | '
                  f'Loss {losses.avg:.4f} | '
                  f'Acc {top1.avg:.2f}%')

    return losses.avg, 100 - top1.avg  # Return error rate


def validate(model, val_loader, criterion, device, epoch):
    """Validate the model."""
    model.eval()

    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()

    with torch.no_grad():
        end = time.time()

        for batch_idx, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # Compute accuracy
            _, predicted = outputs.max(1)
            correct = predicted.eq(targets).sum().item()
            accuracy = 100. * correct / targets.size(0)

            # Update metrics
            losses.update(loss.item(), inputs.size(0))
            top1.update(accuracy, inputs.size(0))

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

    print(f'Validation: Epoch [{epoch}] | '
          f'Loss {losses.avg:.4f} | '
          f'Acc {top1.avg:.2f}% | '
          f'Error {100-top1.avg:.2f}%')

    return losses.avg, 100 - top1.avg  # Return error rate


def adjust_learning_rate(optimizer, epoch, initial_lr, schedule):
    """Adjust learning rate according to schedule."""
    lr = initial_lr
    for milestone in schedule:
        if epoch >= milestone:
            lr *= 0.1

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


def save_checkpoint(state, checkpoint_dir, filename='checkpoint.pth'):
    """Save model checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    torch.save(state, filepath)


def train_model(model_type, epochs=200, batch_size=128, lr=0.1,
                momentum=0.9, weight_decay=1e-4, checkpoint_dir='./checkpoints',
                data_dir='./data', device='cuda'):
    """
    Main training function.

    Args:
        model_type: 'resnet' or 'plain'
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Initial learning rate
        momentum: SGD momentum
        weight_decay: L2 weight decay
        checkpoint_dir: Directory to save checkpoints
        data_dir: Directory for CIFAR-10 data
        device: Device to use ('cuda' or 'cpu')
    """
    # Set up device
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = create_model(model_type)
    model = model.to(device)
    print(f"\nModel: {model_type.upper()}-20")
    print(f"Parameters: {count_parameters(model):,}")

    # Data loaders
    print("\nLoading CIFAR-10 dataset...")
    train_loader, val_loader = get_cifar10_dataloaders(
        data_dir=data_dir, batch_size=batch_size
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr,
                         momentum=momentum, weight_decay=weight_decay)

    # Learning rate schedule: reduce at epochs 80, 120, 160
    lr_schedule = [80, 120, 160]

    # Training history
    history = {
        'model_type': model_type,
        'epochs': epochs,
        'batch_size': batch_size,
        'initial_lr': lr,
        'train_loss': [],
        'train_error': [],
        'val_loss': [],
        'val_error': [],
        'lr': []
    }

    # Training loop
    print(f"\nStarting training for {epochs} epochs...\n")
    best_val_error = 100.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # Adjust learning rate
        current_lr = adjust_learning_rate(optimizer, epoch, lr, lr_schedule)
        print(f"\n{'='*70}")
        print(f"Epoch {epoch}/{epochs} | Learning rate: {current_lr:.6f}")
        print(f"{'='*70}")

        # Train for one epoch
        train_loss, train_error = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # Validate
        val_loss, val_error = validate(
            model, val_loader, criterion, device, epoch
        )

        # Update history
        history['train_loss'].append(train_loss)
        history['train_error'].append(train_error)
        history['val_loss'].append(val_loss)
        history['val_error'].append(val_error)
        history['lr'].append(current_lr)

        # Save checkpoint
        is_best = val_error < best_val_error
        best_val_error = min(val_error, best_val_error)

        checkpoint_state = {
            'epoch': epoch,
            'model_type': model_type,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_val_error': best_val_error,
            'history': history
        }

        # Save current checkpoint
        model_checkpoint_dir = os.path.join(checkpoint_dir, model_type)
        save_checkpoint(checkpoint_state, model_checkpoint_dir,
                       f'checkpoint_epoch_{epoch}.pth')

        # Save best model
        if is_best:
            save_checkpoint(checkpoint_state, model_checkpoint_dir,
                           'best_model.pth')
            print(f"*** New best validation error: {best_val_error:.2f}% ***")

        # Save training history
        history_path = os.path.join(model_checkpoint_dir, 'history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)

    # Training complete
    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"Training complete!")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Best validation error: {best_val_error:.2f}%")
    print(f"{'='*70}\n")

    return history


def main():
    parser = argparse.ArgumentParser(description='Train ResNet or PlainNet on CIFAR-10')
    parser.add_argument('--model', type=str, default='resnet',
                       choices=['resnet', 'plain'],
                       help='Model type: resnet or plain')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.1,
                       help='Initial learning rate')
    parser.add_argument('--momentum', type=float, default=0.9,
                       help='SGD momentum')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay (L2 penalty)')
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--data-dir', type=str, default='./data',
                       help='Directory for CIFAR-10 data')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use for training')

    args = parser.parse_args()

    # Train model
    train_model(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        checkpoint_dir=args.checkpoint_dir,
        data_dir=args.data_dir,
        device=args.device
    )


if __name__ == '__main__':
    main()
