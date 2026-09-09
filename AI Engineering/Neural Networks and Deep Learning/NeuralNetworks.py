"""
NEURAL NETWORKS
===============

1. WHAT IS A NEURAL NETWORK?
----------------------------
A neural network is a machine learning model inspired by the structure of the
human brain. It is composed of layers of interconnected "neurons" that transform
input data through weighted connections and non-linear activation functions.

At its core, a neural network learns to approximate any function by adjusting
the weights of connections to minimise a loss function.

In AI Engineering:
- Powers computer vision (CNNs), natural language processing (Transformers/RNNs),
  speech recognition, and generative AI.
- Foundation of deep learning, which drives modern LLMs and multimodal models.
- Used for both supervised and unsupervised tasks.

2. CORE CONCEPTS
----------------
A. Neuron (Perceptron)
   A single neuron computes:
        z = w1*x1 + w2*x2 + ... + wn*xn + b
        a = activation(z)

B. Activation Functions
   Introduce non-linearity so the network can learn complex patterns.
   - Sigmoid: maps output to (0, 1). Good for probabilities but suffers from
     vanishing gradients.
   - ReLU: f(x) = max(0, x). Fast and helps avoid vanishing gradients.
   - Tanh: maps output to (-1, 1).

C. Layers
   - Input layer: receives raw features.
   - Hidden layers: learn intermediate representations.
   - Output layer: produces final predictions.

D. Forward Propagation
   The process of passing input through the network to obtain predictions.

E. Loss Function
   Measures how far predictions are from targets.
   - Regression: Mean Squared Error (MSE)
   - Classification: Cross-Entropy Loss

F. Backpropagation
   An efficient algorithm to compute gradients of the loss with respect to each
   weight using the chain rule from calculus. These gradients guide weight updates.

G. Gradient Descent
   Iteratively adjusts weights in the direction that reduces the loss.
        w_new = w_old - learning_rate * gradient

H. Multi-Layer Perceptron (MLP)
   A feedforward neural network with one or more hidden layers. MLPs with at
   least one hidden layer and a non-linear activation can approximate any
   continuous function (Universal Approximation Theorem).

I. Training Pipeline
   1. Initialise weights randomly.
   2. Forward pass: compute predictions.
   3. Compute loss.
   4. Backward pass: compute gradients.
   5. Update weights.
   6. Repeat for many epochs.

3. CODE IMPLEMENTATION
----------------------
A simple fully-connected neural network from scratch to solve the XOR problem.
XOR is not linearly separable, so it requires a hidden layer.
"""

import math
import random
from typing import List, Callable


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------
def sigmoid(x: float) -> float:
    """Sigmoid activation function."""
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    else:
        z = math.exp(x)
        return z / (1 + z)


def sigmoid_derivative(a: float) -> float:
    """Derivative of sigmoid given its output a."""
    return a * (1 - a)


def relu(x: float) -> float:
    """ReLU activation function."""
    return max(0.0, x)


def relu_derivative(x: float) -> float:
    """Derivative of ReLU."""
    return 1.0 if x > 0 else 0.0


def tanh(x: float) -> float:
    """Hyperbolic tangent activation."""
    return math.tanh(x)


def tanh_derivative(a: float) -> float:
    """Derivative of tanh given its output a."""
    return 1 - a * a


# ---------------------------------------------------------------------------
# Simple feedforward neural network
# ---------------------------------------------------------------------------
class NeuralNetwork:
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        activation: str = "sigmoid",
    ):
        """Initialise a 2-layer MLP."""
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Choose activation
        if activation == "sigmoid":
            self.activation = sigmoid
            self.activation_derivative = sigmoid_derivative
        elif activation == "relu":
            self.activation = relu
            self.activation_derivative = relu_derivative
        elif activation == "tanh":
            self.activation = tanh
            self.activation_derivative = tanh_derivative
        else:
            raise ValueError("Unsupported activation")

        # Random initialisation with small values
        random.seed(42)
        self.weights_ih = [[random.uniform(-0.5, 0.5) for _ in range(input_size)] for _ in range(hidden_size)]
        self.bias_h = [random.uniform(-0.5, 0.5) for _ in range(hidden_size)]
        self.weights_ho = [[random.uniform(-0.5, 0.5) for _ in range(hidden_size)] for _ in range(output_size)]
        self.bias_o = [random.uniform(-0.5, 0.5) for _ in range(output_size)]

        # Storage for forward pass (needed for backprop)
        self.hidden_inputs = [0.0] * hidden_size
        self.hidden_outputs = [0.0] * hidden_size
        self.final_inputs = [0.0] * output_size
        self.final_outputs = [0.0] * output_size

    def forward(self, inputs: List[float]) -> List[float]:
        """Compute forward pass and return output."""
        # Hidden layer
        for i in range(self.hidden_size):
            z = sum(self.weights_ih[i][j] * inputs[j] for j in range(self.input_size)) + self.bias_h[i]
            self.hidden_inputs[i] = z
            self.hidden_outputs[i] = self.activation(z)

        # Output layer
        for i in range(self.output_size):
            z = sum(self.weights_ho[i][j] * self.hidden_outputs[j] for j in range(self.hidden_size)) + self.bias_o[i]
            self.final_inputs[i] = z
            self.final_outputs[i] = sigmoid(z)

        return self.final_outputs

    def backward(
        self, inputs: List[float], targets: List[float], learning_rate: float
    ) -> float:
        """Perform backpropagation and update weights. Return the loss."""
        # Output error
        output_errors = [
            self.final_outputs[i] - targets[i] for i in range(self.output_size)
        ]

        # Output gradients (sigmoid output)
        output_gradients = [
            output_errors[i] * sigmoid_derivative(self.final_outputs[i])
            for i in range(self.output_size)
        ]

        # Hidden layer errors
        hidden_errors = [0.0] * self.hidden_size
        for j in range(self.hidden_size):
            error = sum(output_gradients[i] * self.weights_ho[i][j] for i in range(self.output_size))
            hidden_errors[j] = error

        # Hidden gradients
        hidden_gradients = [
            hidden_errors[j] * self.activation_derivative(self.hidden_outputs[j])
            for j in range(self.hidden_size)
        ]

        # Update hidden-to-output weights
        for i in range(self.output_size):
            for j in range(self.hidden_size):
                self.weights_ho[i][j] -= learning_rate * output_gradients[i] * self.hidden_outputs[j]
            self.bias_o[i] -= learning_rate * output_gradients[i]

        # Update input-to-hidden weights
        for j in range(self.hidden_size):
            for k in range(self.input_size):
                self.weights_ih[j][k] -= learning_rate * hidden_gradients[j] * inputs[k]
            self.bias_h[j] -= learning_rate * hidden_gradients[j]

        # Return MSE loss
        return sum(e ** 2 for e in output_errors) / self.output_size

    def train(
        self,
        X: List[List[float]],
        y: List[List[float]],
        learning_rate: float = 0.5,
        epochs: int = 10_000,
    ):
        """Train the network on given data."""
        for epoch in range(epochs):
            total_loss = 0.0
            for inputs, targets in zip(X, y):
                self.forward(inputs)
                loss = self.backward(inputs, targets, learning_rate)
                total_loss += loss
            avg_loss = total_loss / len(X)
            if epoch % 1000 == 0:
                print(f"  Epoch {epoch:>5}: loss = {avg_loss:.6f}")

    def predict(self, X: List[List[float]]) -> List[List[float]]:
        """Return predictions for a list of inputs."""
        return [self.forward(x) for x in X]


# ---------------------------------------------------------------------------
# Demo: XOR problem
# ---------------------------------------------------------------------------
def demo_xor():
    """
    XOR is the classic problem that a single-layer perceptron cannot solve.
    A neural network with one hidden layer can learn the non-linear decision
    boundary required.
    """
    X = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
    ]
    y = [[0], [1], [1], [0]]

    print("Neural Network Demo: XOR Problem")
    print("Architecture: 2 inputs -> 4 hidden -> 1 output")
    print("Training...")

    nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, activation="sigmoid")
    nn.train(X, y, learning_rate=0.5, epochs=10_000)

    print("\nPredictions after training:")
    print(f"{'Input':>10} | {'Target':>8} | {'Output':>10} | {'Prediction':>12}")
    print("-" * 55)
    for inputs, target in zip(X, y):
        output = nn.forward(inputs)[0]
        prediction = 1 if output >= 0.5 else 0
        print(f"{str(inputs):>10} | {target[0]:>8} | {output:>10.4f} | {prediction:>12}")


# ---------------------------------------------------------------------------
# Demo: Why a single perceptron cannot solve XOR
# ---------------------------------------------------------------------------
def demo_xor_not_linearly_separable():
    """
    Show that no straight line can separate XOR classes in the input space.
    This motivates the need for hidden layers.
    """
    print("\nXOR is not linearly separable")
    print("  Points (0,0) and (1,1) → class 0")
    print("  Points (0,1) and (1,0) → class 1")
    print("  No single straight line can separate these two classes.")
    print("  A hidden layer creates new feature representations that make XOR linearly separable.")


# ---------------------------------------------------------------------------
# Demo: Activation functions
# ---------------------------------------------------------------------------
def demo_activations():
    """Visualise activation function outputs (text table)."""
    inputs = [-3, -1, 0, 1, 3]
    print("\nActivation Function Outputs")
    print(f"{'x':>5} | {'Sigmoid':>8} | {'ReLU':>8} | {'Tanh':>8}")
    print("-" * 38)
    for x in inputs:
        print(f"{x:>5.2f} | {sigmoid(x):>8.4f} | {relu(x):>8.4f} | {tanh(x):>8.4f}")


# ---------------------------------------------------------------------------
# Demo: Forward pass step-by-step
# ---------------------------------------------------------------------------
def demo_forward_pass():
    """Manually trace a forward pass through a tiny network."""
    print("\nForward Pass Trace (2 -> 2 -> 1)")
    nn = NeuralNetwork(input_size=2, hidden_size=2, output_size=1, activation="sigmoid")

    # Manually set weights for reproducible demo
    nn.weights_ih = [[0.5, 0.3], [0.2, 0.4]]
    nn.bias_h = [0.1, -0.1]
    nn.weights_ho = [[0.6, -0.3]]
    nn.bias_o = [0.2]

    inputs = [1.0, 0.5]
    output = nn.forward(inputs)
    print(f"  Inputs:  {inputs}")
    print(f"  Hidden outputs: {[round(h, 4) for h in nn.hidden_outputs]}")
    print(f"  Final output: {output[0]:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_activations()
    demo_xor_not_linearly_separable()
    demo_forward_pass()
    demo_xor()
