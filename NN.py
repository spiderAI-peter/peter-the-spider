import math
import numpy as np

# How much the wights are changed during training - smaller rate = smaller adjustments
learning_rate = 0.001

#no negative numbers through neuron
def relu(x):
    return np.maximum(0, x)

def relu_back(x):

    return (x > 0).astype(float)

# Basic neuron calculation using inputs, weights, and a bias
# Each input is multiplied by its corresponding weight before being added together
# The bias allows the neuron to adjust its output independently of the inputs
# (x1 * w1) + (x2 * w2) + b
def neuron(inputs, weights, bias):

    result = np.dot(inputs, weights) + bias

    return result

def hidden_layer(inputs, weights, biases):

    result = np.dot(inputs, weights) + biases

    return relu(result)

# Converts a frame into input values
def create_input(frame):
    phase = frame / 12

    inputs = np.array([
        math.sin(2 * math.pi * phase),
        math.cos(2 * math.pi * phase)
    ])

    return inputs

def calculate_loss(actual, predicted):

    difference = actual - predicted

    # Squares so neg and pos errors don't cancel eachother out
    squared_difference = difference ** 2

    # Calculates average error - smaller loss means closer to target
    loss = np.mean(squared_difference)

    return loss

# Training the NN with inputs and their expected outputs
def train_network(model, X_train, y_train, epochs, learning_rate):

    for epoch in range(epochs):

        total_loss = 0

        # Randomise training example order
        order = np.random.permutation(len(X_train))

        for i in order:

            inputs = X_train[i]
            actual = y_train[i]

            # Forward propagation
            predicted = model.forward(inputs)

            # Calculate loss
            loss = calculate_loss(actual, predicted)

            total_loss += loss

            # Backpropagation
            gradients = model.backward(actual)

            # Update weights
            model.update_weights(gradients, learning_rate)

        # Average loss for this epoch
        average_loss = total_loss / len(X_train)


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

        self.input = x

        self.z1 = np.dot(x, self.weights[0]) + self.biases[0]
        self.a1 = relu(self.z1)

        self.z2 = np.dot(self.a1, self.weights[1]) + self.biases[1]
        self.a2 = relu(self.z2)

        self.output = np.dot(self.a2, self.weights[2]) + self.biases[2]

        return self.output
    
    def backward(self, actual):

        # Output layer
        delta3 = (2 / 24) * (self.output - actual)

        # Gradients for output layer
        dw3 = np.outer(self.a2, delta3)
        db3 = delta3

        # Hidden layer 2
        delta2 = np.dot(delta3, self.weights[2].T)
        delta2 = delta2 * relu_back(self.z2)

        dw2 = np.outer(self.a1, delta2)
        db2 = delta2
        
    def update_weights(self, gradients, learning_rate):

        weight_gradients, bias_gradients = gradients

        for i in range(3):

            self.weights[i] -= learning_rate * weight_gradients[i]

            self.biases[i] -= learning_rate * bias_gradients[i]


model = SpiderNN()

# Generate one input
inputs = create_input(0)

# Example target: 24 joint angles
actual = np.random.uniform(-1, 1, 24)

# Forward propagation
predicted = model.forward(inputs)

# Calculate loss
loss = calculate_loss(actual, predicted)

# Backpropagation
gradients = model.backward(actual)

# Update weights
model.update_weights(gradients, 0.001)

print("Loss:", loss)