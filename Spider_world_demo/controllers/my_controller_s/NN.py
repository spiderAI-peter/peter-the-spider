import math
import torch
import torch.nn as nn



def create_input(frame):
    phase = frame / 12

    x = [
        math.sin(2 * math.pi * phase),
        math.cos(2 * math.pi * phase)
    ]

    return torch.tensor(x, dtype=torch.float32)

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