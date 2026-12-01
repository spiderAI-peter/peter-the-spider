import math
import numpy as np


#no negative numbers through neuron
def relu(x):
    return np.maximum(0, x)

# (x1 * w1) + (x2 * w2) + b
def neuron(inputs, weights, bias):

    result = np.dot(inputs, weights) + bias

    return result

def hidden_layer(inputs, weights, biases):

    result = np.dot(inputs, weights) + biases

    return relu(result)

def create_input(frame):
    phase = frame / 12

    inputs = np.array([
        math.sin(2 * math.pi * phase),
        math.cos(2 * math.pi * phase)
    ])

    return inputs

def calculate_loss(actual, predicted):

    difference = actual - predicted

    squared_difference = difference ** 2

    loss = np.mean(squared_difference)

    return loss


class SpiderNN:

    def __init__(self):
        # NumPy dense layers: 2 -> 64 -> 64 -> 24.
        self.weights = [
            np.random.uniform(-np.sqrt(6 / 66), np.sqrt(6 / 66), (2, 64)),
            np.random.uniform(-np.sqrt(6 / 128), np.sqrt(6 / 128), (64, 64)),
            np.random.uniform(-np.sqrt(6 / 88), np.sqrt(6 / 88), (64, 24)),
        ]
        self.biases = [np.zeros(64), np.zeros(64), np.zeros(24)]

    def forward(self, x):

        x = hidden_layer(x, self.weights[0], self.biases[0])

        x = hidden_layer(x, self.weights[1], self.biases[1])

        x = np.dot(x, self.weights[2]) + self.biases[2]

        return x