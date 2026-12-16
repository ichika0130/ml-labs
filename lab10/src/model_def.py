"""The Lab 7 CNN, copied here so that the service and CI do not depend on the lab07 folder.

conv3x3(1->32) -> ReLU -> maxpool -> conv3x3(32->64) -> ReLU -> maxpool -> conv3x3(64->128) -> ReLU
-> flatten -> Linear(6272->150) -> ReLU -> Linear(150->10)   (1,035,132 parameters)
"""
import torch
import torch.nn.functional as F
from torch import nn

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class CNN(nn.Module):
    def __init__(self, c1, c2, c3, hidden):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.fc1 = nn.Linear(c3 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc1(torch.flatten(x, 1)))
        return self.fc2(x)
