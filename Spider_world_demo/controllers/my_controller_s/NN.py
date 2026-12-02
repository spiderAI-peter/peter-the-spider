import math
import json
import random as rd

learning_rate = 0.001

def read_training_genes (line,filename="good_data.json"):
    try:
        with open(filename, "r", encoding="utf-8") as f:
            for current_line, record_line in enumerate(f):
                if current_line != line:
                    continue

                try:
                    return json.loads(record_line)["genes"]
                except (json.JSONDecodeError, KeyError):
                    return []
    except FileNotFoundError:
        return []
    return []



#no negative numbers through neuron
def relu(values):
    result = []

    for value in values:
        result.append(max(0, value))

    return result

def calculate_loss(actual, predicted):
    total = 0

    for i in range(len(actual)):
        difference = actual[i] - predicted[i]
        total += difference ** 2

    return total / len(actual)

def create_input(frame):
    phase = frame / 12

    #outputs [(n,m),(o,p)......]
    inputs = [
        math.sin(2 * math.pi * phase),
        math.cos(2 * math.pi * phase)
    ]
    

    return inputs

def create_training_template(line):
    x_train = []
    y_train = []
    
    ga_gait = read_training_genes(line)

    for frame in range(12):

        # Input: frame cycle (sin and cos)
        x_train.append(create_input(frame))

        # Target: GA joint angles for that frame
        y_train.append(ga_gait[frame])
        
    return x_train, y_train
    
def train_network(model, line, epochs, learning_rate):
    for _ in range(epochs):
        total_loss = 0

        x_train, y_train = create_training_template(line)
        
        # Randomise training example order
        order = list(range(len(x_train)))
        rd.shuffle(order)

        for i in order:
            inputs = x_train[i]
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
        average_loss = total_loss / len(x_train)
        
    #reads the lines from the json file as genes for data training
def read_genes(filename="good_data.json"):
    try:
        with open(filename, "r", encoding="utf-8") as f:
            records = f.readlines()
    except FileNotFoundError:
        return None

    for line in reversed(records):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue

    return None


class SpiderNN:

    def __init__(self, n_inputs=2):
        
        limit1 = math.sqrt(6 / (n_inputs + 64))
        limit2 = math.sqrt(6 / 128)
        limit3 = math.sqrt(6 / 88)

        self.weights = [
            [[rd.uniform(-limit1, limit1) for _ in range(64)] for _ in range(n_inputs)],

            [[rd.uniform(-limit2, limit2) for _ in range(64)] for _ in range(64)],

            [[rd.uniform(-limit3, limit3) for _ in range(24)] for _ in range(64)]
        ]

        self.biases = [
            [0.0 for _ in range(64)],
            [0.0 for _ in range(64)],
            [0.0 for _ in range(24)]
        ]
        
        
    # (x1 * w1) + (x2 * w2) + b (with no negative)
    def hidden_layer(self,inputs, weights, biases):
        result = []
        
        for j in range(len(biases)):
            total = biases[j]
            
            for i in range(len(inputs)):
                total += inputs[i] * weights[i][j]
                
            result.append(total)
        return result
    
    def outer(self,a, b):
        result = []
        
        for i in range(len(a)):
            row = []

            for j in range(len(b)):
                row.append(a[i] * b[j])
                
            result.append(row)
        return result

    
    def dot(self,vector, weights):

        result = []

        for i in range(len(weights)):

            total = 0

            for j in range(len(vector)):
                total += vector[j] * weights[i][j]

            result.append(total)

        return result
    
    def forward(self, x):
            self.input = x
    
            # Input -> Hidden layer 1
            self.z1 = self.hidden_layer(x, self.weights[0], self.biases[0])
            self.a1 = relu(self.z1)
    
            # Hidden layer 1 -> Hidden layer 2
            self.z2 = self.hidden_layer(self.a1, self.weights[1], self.biases[1])
            self.a2 = relu(self.z2)
    
            # Hidden layer 2 -> Output
            self.output = self.hidden_layer(self.a2, self.weights[2], self.biases[2])
    
            return self.output
    
    def backward(self, actual):
        # Output layer
        delta3 = [
            (2 / len(self.output)) * (self.output[i] - actual[i])
            for i in range(len(self.output))
        ]

        # Gradients for output layer
        dw3 = self.outer(self.a2, delta3)
        db3 = delta3

        # Hidden layer 2
        delta2 = [
            sum(delta3[k] * self.weights[2][j][k] for k in range(len(delta3)))
            for j in range(len(self.z2))
        ]
        delta2 = [
            delta2[i] * (1.0 if self.z2[i] > 0 else 0.0)
            for i in range(len(delta2))
        ]

        dw2 = self.outer(self.a1, delta2)
        db2 = delta2

        # Hidden layer 1
        delta1 = [
            sum(delta2[k] * self.weights[1][j][k] for k in range(len(delta2)))
            for j in range(len(self.z1))
        ]
        delta1 = [
            delta1[i] * (1.0 if self.z1[i] > 0 else 0.0)
            for i in range(len(delta1))
        ]

        dw1 = self.outer(self.input, delta1)
        db1 = delta1

        # update_weights() expects (weight_gradients, bias_gradients)
        return [dw1, dw2, dw3], [db1, db2, db3]

    def update_weights(self, gradients, learning_rate):

        weight_gradients, bias_gradients = gradients

        for i in range(3):
            for j in range(len(self.weights[i])):
                for k in range(len(self.weights[i][j])):
                    self.weights[i][j][k] -= learning_rate * weight_gradients[i][j][k]

            for j in range(len(self.biases[i])):
                self.biases[i][j] -= learning_rate * bias_gradients[i][j]


if __name__ == "__main__":
    model = SpiderNN()

    # Generate one input
    inputs = create_input(0)

    # Example target: 24 joint angles
    actual = [rd.uniform(-1, 1) for _ in range(24)]

    # Forward propagation
    predicted = model.forward(inputs)

    # Calculate loss
    loss = calculate_loss(actual, predicted)

    # Backpropagation
    gradients = model.backward(actual)

    # Update weights
    model.update_weights(gradients, 0.001)

    print("Loss:", loss)