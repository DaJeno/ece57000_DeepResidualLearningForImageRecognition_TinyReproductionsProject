"""
Neural network model implementations for ResNet reproduction study.
Implements both Plain networks and Residual networks for CIFAR-10.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """
    Basic residual block with two 3x3 convolutional layers.
    Used in ResNet-20 architecture for CIFAR-10.
    """
    def __init__(self, in_channels, out_channels, stride=1, use_residual=True):
        super(BasicBlock, self).__init__()
        self.use_residual = use_residual

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection for dimension matching
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.use_residual:
            out += self.shortcut(identity)  # Skip connection

        out = F.relu(out)
        return out


class ResNet20(nn.Module):
    """
    20-layer Residual Network for CIFAR-10.
    Architecture: 1 conv + 3 stages (each with 3 blocks) + 1 fc = 20 layers.
    """
    def __init__(self, num_classes=10, use_residual=True):
        super(ResNet20, self).__init__()
        self.use_residual = use_residual
        self.in_channels = 16

        # Initial convolution
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # Three stages with 3 blocks each
        self.stage1 = self._make_stage(16, 3, stride=1)
        self.stage2 = self._make_stage(32, 3, stride=2)
        self.stage3 = self._make_stage(64, 3, stride=2)

        # Global average pooling and fully connected layer
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

        # Weight initialization
        self._initialize_weights()

    def _make_stage(self, out_channels, num_blocks, stride):
        """Create a stage with specified number of blocks."""
        layers = []
        # First block may downsample
        layers.append(BasicBlock(self.in_channels, out_channels,
                                 stride, self.use_residual))
        self.in_channels = out_channels

        # Remaining blocks
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels,
                                     1, self.use_residual))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialize weights using He initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                       nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        # Three stages
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        # Global average pooling and classification
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


class PlainNet20(nn.Module):
    """
    20-layer Plain Network for CIFAR-10 (without residual connections).
    Identical architecture to ResNet20 but without skip connections.
    """
    def __init__(self, num_classes=10):
        super(PlainNet20, self).__init__()
        self.resnet = ResNet20(num_classes=num_classes, use_residual=False)

    def forward(self, x):
        return self.resnet(x)


def create_model(model_type='resnet', num_classes=10):
    """
    Factory function to create models.

    Args:
        model_type: 'resnet' or 'plain'
        num_classes: Number of output classes (default: 10 for CIFAR-10)

    Returns:
        PyTorch model
    """
    if model_type.lower() == 'resnet':
        return ResNet20(num_classes=num_classes, use_residual=True)
    elif model_type.lower() == 'plain':
        return PlainNet20(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model):
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Test model creation
    resnet = create_model('resnet')
    plain = create_model('plain')

    print(f"ResNet20 parameters: {count_parameters(resnet):,}")
    print(f"PlainNet20 parameters: {count_parameters(plain):,}")

    # Test forward pass
    x = torch.randn(2, 3, 32, 32)

    with torch.no_grad():
        y_resnet = resnet(x)
        y_plain = plain(x)

    print(f"ResNet output shape: {y_resnet.shape}")
    print(f"Plain output shape: {y_plain.shape}")
