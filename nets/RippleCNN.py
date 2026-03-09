import torch
import torch.nn as nn
import torch.nn.functional as F

class RippleCNN(nn.Module):
    def __init__(self, num_classes=2, input_size=(41, 41)):
        super(RippleCNN, self).__init__()

        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(1, 16, kernel_size=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            # Conv Block 2
            nn.Conv2d(16, 32, kernel_size=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            # Conv Block 3
            nn.Conv2d(32, 32, kernel_size=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            # Conv Block 4
            nn.Conv2d(32, 64, kernel_size=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            # Conv Block 5
            nn.Conv2d(64, 64, kernel_size=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),

            # Conv Block 6
            nn.Conv2d(64, 128, kernel_size=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # 🔎 Compute flattened feature size dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, *input_size)
            feat = self.features(dummy)
            self.flatten_dim = feat.view(1, -1).size(1)

        self.classifier = nn.Sequential(
            nn.Linear(self.flatten_dim, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)   # flatten
        x = self.classifier(x)
        return x
