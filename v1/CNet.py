from typing import Tuple
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = x
        out = nn.ReLU(inplace=True)(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(residual)
        out = nn.ReLU(inplace=True)(out)
        return out

class CNet(nn.Module):
    """
    Neural network model consisting of layers proposed by AlexNet paper.
    """
    def __init__(self, num_classes: int = None, dropout: float = 0.3, 
                 im_dim: Tuple[int, int] = (200, 800), regression: bool = False) -> None:
        """
        Define and allocate layers for this neural net.
        Args:
            num_classes (int): number of classes for classification (ignored if regression=True)
            dropout (float): dropout probability
            im_dim (tuple): input image dimensions (height, width)
            regression (bool): whether to use regression (1 output) or classification
        """
        super().__init__()
        
        # Set output dimension based on regression flag
        self.output_dim = 1 if regression else (num_classes or 12)
        self.regression = regression
        
        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=(5, 7), stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = ResidualBlock(32, 64, stride=1)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, 128, stride=2)
        
        # Calculate the flattened feature size
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, im_dim[0], im_dim[1])
            x = self.initial(dummy_input)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            flattened_size = x.numel() // x.size(0)
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(flattened_size, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.output_dim)  # Use self.output_dim instead of num_classes
        )

    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, x):
        """
        Pass the input through the net.
        Args:
            x (Tensor): input tensor
        Returns:
            output (Tensor): output tensor
        """
        x = TF.autocontrast(x)
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x.squeeze(1) if self.regression else x
