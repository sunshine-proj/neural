
import numpy as np


class MLP:

    def __init__(
        self,
        layers,
        learning_rate=0.1,
        activation="relu"
    ):

        self.layers = layers
        self.learning_rate = learning_rate
        self.activation = activation

        self.weights = []
        self.biases = []

        # Initialize weights and biases
        for i in range(len(layers) - 1):

            n_in = layers[i]
            n_out = layers[i + 1]

            # He initialization for ReLU
            if activation == "relu":
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(1.0 / n_in)

            W = np.random.randn(n_in, n_out) * scale
            b = np.zeros((1, n_out))

            self.weights.append(W)
            self.biases.append(b)

    # ------------------------------------------------
    # Activation functions
    # ------------------------------------------------

    def activate(self, z):

        if self.activation == "relu":
            return np.maximum(0, z)

        elif self.activation == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

        elif self.activation == "tanh":
            return np.tanh(z)

        return z

    def activate_derivative(self, z):

        if self.activation == "relu":
            return (z > 0).astype(float)

        elif self.activation == "sigmoid":
            s = self.activate(z)
            return s * (1 - s)

        elif self.activation == "tanh":
            return 1 - np.tanh(z) ** 2

        return np.ones_like(z)

    # ------------------------------------------------
    # Forward propagation
    # ------------------------------------------------

    def forward(self, X):

        self.activations = [X]
        self.z_values = []

        a = X

        for i in range(len(self.weights)):

            z = np.dot(a, self.weights[i]) + self.biases[i]

            self.z_values.append(z)

            # Hidden layers use selected activation
            # Output layer uses sigmoid
            if i == len(self.weights) - 1:
                a = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
            else:
                a = self.activate(z)

            self.activations.append(a)

        return a

    # ------------------------------------------------
    # Loss function
    # ------------------------------------------------

    def loss(self, y_true, y_pred):

        return np.mean((y_true - y_pred) ** 2)

    # ------------------------------------------------
    # Backpropagation
    # ------------------------------------------------

    def backward(self, y):

        m = y.shape[0]

        gradients_w = [None] * len(self.weights)
        gradients_b = [None] * len(self.biases)

        # Output layer gradient
        y_pred = self.activations[-1]

        delta = (2 / m) * (y_pred - y)

        # Derivative of sigmoid output
        delta *= y_pred * (1 - y_pred)

        # Backpropagate through layers
        for i in reversed(range(len(self.weights))):

            gradients_w[i] = np.dot(
                self.activations[i].T,
                delta
            )

            gradients_b[i] = np.sum(
                delta,
                axis=0,
                keepdims=True
            )

            if i > 0:

                delta = np.dot(
                    delta,
                    self.weights[i].T
                )

                delta *= self.activate_derivative(
                    self.z_values[i - 1]
                )

        # Update weights and biases
        for i in range(len(self.weights)):

            self.weights[i] -= (
                self.learning_rate * gradients_w[i]
            )

            self.biases[i] -= (
                self.learning_rate * gradients_b[i]
            )

    # ------------------------------------------------
    # Training
    # ------------------------------------------------

    def train(self, X, y, epochs=10000):

        for epoch in range(epochs):

            # Forward propagation
            prediction = self.forward(X)

            # Calculate error
            error = self.loss(y, prediction)

            # Backpropagation
            self.backward(y)

            if epoch % 1000 == 0:

                print(
                    f"Epoch: {epoch:5d} | "
                    f"Loss: {error:.6f}"
                )

    # ------------------------------------------------
    # Prediction
    # ------------------------------------------------

    def predict(self, X):

        return self.forward(X)


# ====================================================
# XOR EXAMPLE
# ====================================================

if __name__ == "__main__":

    # Input dataset
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    # Expected output
    y = np.array([
        [0],
        [1],
        [1],
        [0]
    ], dtype=float)

    # Create neural network
    #
    # 2 inputs
    # 4 neurons in hidden layer 1
    # 3 neurons in hidden layer 2
    # 1 output

    nn = MLP(
        layers=[2, 4, 3, 1],
        learning_rate=0.1,
        activation="relu"
    )

    # Train network
    nn.train(
        X,
        y,
        epochs=10000
    )

    # Test predictions
    print("\nPredictions:")

    predictions = nn.predict(X)

    for i in range(len(X)):

        print(
            f"Input: {X[i]} "
            f"Expected: {y[i][0]} "
            f"Predicted: {predictions[i][0]:.4f}"
        )

    # Classification
    print("\nClassification:")

    print((predictions >= 0.5).astype(int))
