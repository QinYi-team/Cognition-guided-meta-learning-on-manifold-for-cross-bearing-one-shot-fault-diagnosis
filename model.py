import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, use_pool=True, use_relu=True):
        super().__init__()
        self.use_pool = use_pool
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True) if use_relu else nn.Identity()
        if use_pool:
            self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        if self.use_pool:
            x = self.pool(x)
        return x

class InceptionModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # Reduce the number of channels in each branch
        self.branch1x1 = ConvBlock(in_channels, 6, kernel_size=1, use_pool=False)

        self.branch5x5_1 = ConvBlock(in_channels, 4, kernel_size=1, use_pool=False)
        self.branch5x5_2 = ConvBlock(4, 6, kernel_size=5, padding=4, dilation=2, use_pool=False)

        self.branch3x3dbl_1 = ConvBlock(in_channels, 4, kernel_size=1, use_pool=False)
        self.branch3x3dbl_2 = ConvBlock(4, 6, kernel_size=3, padding=2, dilation=2, use_pool=False)
        self.branch3x3dbl_3 = ConvBlock(6, 6, kernel_size=3, padding=4, dilation=4, use_pool=False)

        self.branch_pool = ConvBlock(in_channels, 6, kernel_size=1, use_pool=False)

    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch5x5 = self.branch5x5_1(x)
        branch5x5 = self.branch5x5_2(branch5x5)
        branch3x3dbl = self.branch3x3dbl_1(x)
        branch3x3dbl = self.branch3x3dbl_2(branch3x3dbl)
        branch3x3dbl = self.branch3x3dbl_3(branch3x3dbl)
        branch_pool = F.avg_pool1d(x, kernel_size=3, stride=1, padding=1)
        branch_pool = self.branch_pool(branch_pool)

        outputs = [branch1x1, branch5x5, branch3x3dbl, branch_pool]
        return torch.cat(outputs, 1)  # This now approximates a total of 24 channels

class CNN4Backbone(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.conv1 = ConvBlock(channels, 64, kernel_size=7, stride=1, padding=3)
        self.conv2 = ConvBlock(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = ConvBlock(64, 64, kernel_size=3, stride=1, padding=2, dilation=2)
        self.inception1 = InceptionModule(64)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)  # Adaptive pooling to reduce to one feature per channel

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.inception1(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        return x

class Net4CNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.features = CNN4Backbone(channels)

    def forward(self, x):
        return self.features(x)

if __name__ == "__main__":
    model = Net4CNN(1)  # 使用单通道输入
    print(model)

    device = torch.device('cpu')
    # Create an example input tensor and move to device
    input_tensor = torch.randn(1, 1, 1024).to(device) 
    output = model(input_tensor)  # Forward propagation
    print(output.shape)  # Output shape