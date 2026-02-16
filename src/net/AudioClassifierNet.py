import torch.nn as nn


class AudioClassifierNet(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1 -> 32
            # [B, 1, 64, 200] -> [B, 32, 32, 100]
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False), #ouptut of convolution is (input size+2*padding-kernekl_size)/stride+1
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),            # downsample
            nn.Dropout2d(0.05),         # light spatial dropout

            # Block 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),

            # Block 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # -> [B,128,1,1]
            nn.Flatten(),                  # -> [B,128]
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x









import torch.nn as nn





class AudioClassifierNet(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), #ouptut of convolution is (input size+2*padding-kernekl_size)/stride+1
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),   # -> [B,16,32,100]

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),   # -> [B,32,16,50]

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),   # -> [B,64,8,25]
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),  # -> [B,64,1,1]
            nn.Flatten(),                 # -> [B,64]
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)      # -> [B,10]
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x