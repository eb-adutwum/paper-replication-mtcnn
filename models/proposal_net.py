import torch
import torch.nn as nn
import torch.nn.functional as F

class PNet(nn.Module):
    """
    Proposal Network (P-Net) for MTCNN face detection.
    This network generates candidate face regions and their corresponding bounding box regression values.
    """
    def __init__(self):
        super(PNet, self).__init__()
        # size 12 x 12 x 3
        self.conv1 = nn.Conv2d(3, 10, kernel_size=3)
        self.prelu1 = nn.PReLU(10)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # size 5 x 5 x 10
        self.conv2 = nn.Conv2d(10, 16, kernel_size=3) # size 3 x 3 x 16
        self.prelu2 = nn.PReLU(16)

        # size 3 x 3 x 16
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3) # size 1 x 1 x 32
        self.prelu3 = nn.PReLU(32)

        # heads
        self.classification_head = nn.Conv2d(32, 1, kernel_size=1) # size 1 x 1 x 1
        self.regression_head = nn.Conv2d(32, 4, kernel_size=1) # size 1 x 1 x 4
        self.landmark_head = nn.Conv2d(32, 10, kernel_size=1) # size 1 x 1 x 10


    def forward(self, x):
        x = self.conv1(x)
        x = self.prelu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.prelu2(x)

        x = self.conv3(x)
        x = self.prelu3(x)

        classification = torch.sigmoid(self.classification_head(x))
        regression = self.regression_head(x)
        landmark = self.landmark_head(x)

        return classification, regression, landmark

