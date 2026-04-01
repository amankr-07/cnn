import torch
import torch.nn as nn


class MultiLabelCOCONet(nn.Module):
    """Simple multi-label CNN: 3 conv blocks -> GAP -> sigmoid outputs."""

    def __init__(self, num_classes: int):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        return torch.sigmoid(self.fc(x))