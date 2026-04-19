import torch
import torch.nn as nn


class ONet(nn.Module):
    """
    Output Network (O-Net) for MTCNN.
    Input: 48 x 48 x 3
    """

    def __init__(self):
        super(ONet, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)
        self.prelu1 = nn.PReLU(32)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.prelu2 = nn.PReLU(64)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.conv3 = nn.Conv2d(64, 64, kernel_size=3)
        self.prelu3 = nn.PReLU(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        self.conv4 = nn.Conv2d(64, 128, kernel_size=2)
        self.prelu4 = nn.PReLU(128)

        self.fc = nn.Linear(128 * 3 * 3, 256)
        self.prelu5 = nn.PReLU(256)

        self.classification_head = nn.Linear(256, 1)
        self.regression_head = nn.Linear(256, 4)
        self.landmark_head = nn.Linear(256, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.prelu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.prelu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.prelu3(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = self.prelu4(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.prelu5(x)

        classification = torch.sigmoid(self.classification_head(x))
        regression = self.regression_head(x)
        landmark = self.landmark_head(x)

        return classification, regression, landmark
