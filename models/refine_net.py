import torch
import torch.nn as nn


class RNet(nn.Module):
    """
    Refine Network (R-Net) for MTCNN.
    Input: 24 x 24 x 3
    """

    def __init__(self):
        super(RNet, self).__init__()

        self.conv1 = nn.Conv2d(3, 28, kernel_size=3)
        self.prelu1 = nn.PReLU(28)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.conv2 = nn.Conv2d(28, 48, kernel_size=3)
        self.prelu2 = nn.PReLU(48)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        self.conv3 = nn.Conv2d(48, 64, kernel_size=2)
        self.prelu3 = nn.PReLU(64)

        self.fc = nn.Linear(64 * 3 * 3, 128)
        self.prelu4 = nn.PReLU(128)

        self.classification_head = nn.Linear(128, 1)
        self.regression_head = nn.Linear(128, 4)
        self.landmark_head = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.prelu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.prelu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.prelu3(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.prelu4(x)

        classification = torch.sigmoid(self.classification_head(x))
        regression = self.regression_head(x)
        landmark = self.landmark_head(x)

        return classification, regression, landmark
