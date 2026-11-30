import math
import numpy as np


import torch
import torch.nn as nn

#no negative numbers through neuron
def relu(x):
    return max(0, x)

# (x1 * w1) + (x2 * w2) + b
def neuron(inputs, weights, bias):

    result = np.dot(inputs, weights) + bias

    return result

def create_input(frame):
    phase = frame / 12

    inputs = np.array([
        math.sin(2 * math.pi * phase),
        math.cos(2 * math.pi * phase)
    ])

    return inputs



class SpiderNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(2, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, 24)
        )

    def forward(self, x):
        return self.network(x)