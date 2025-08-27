import torch
import torch.nn as nn
from typing import List


class MNISTModel(nn.Module):
    def __init__(self, hidden_dims: List[int], num_classes: int):
        super().__init__()

        self.hidden_dims = hidden_dims
        self.num_classes = num_classes

        # Build feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2),  # 14x14

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),  # 7x7
            
            nn.Flatten(),
        )

        # Compute the flattened feature size
        dummy_input = torch.zeros(1, 1, 28, 28)
        with torch.no_grad():
            out = self.feature_extractor(dummy_input)
        self.feature_dim = out.shape[1]

        # Add intermediate layers to feature extractor
        self.feature_extractor = nn.Sequential(
            self.feature_extractor,
            nn.Linear(self.feature_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU()
        )

        # Classifier only contains the final classification layer
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        output = self.classifier(features)
        return output


class CNN(nn.Module):
    def __init__(self, hidden_dims: List[int], num_classes: int):
        super().__init__()

        self.hidden_dims = hidden_dims
        self.num_classes = num_classes

        # Build feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # Fixed: 32 input channels, not 3
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2),  # 8x8
            
            nn.Flatten(),
        )

        # Compute the flattened feature size
        dummy_input = torch.zeros(1, 3, 32, 32)
        with torch.no_grad():
            out = self.feature_extractor(dummy_input)
        self.feature_dim = out.shape[1]

        # Add intermediate layers to feature extractor
        self.feature_extractor = nn.Sequential(
            self.feature_extractor,
            nn.Linear(self.feature_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU()
        )

        # Classifier only contains the final classification layer
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        output = self.classifier(features)
        return output