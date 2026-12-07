import numpy as np


class DeepNeuralNetwork:

    def __init__(self, layer_sizes, learning_rate=0.01):

        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate

        self.num_layers = len(layer_sizes) - 1

        self.weights = []
        self.biases = []

        # Initialize weights using He initialization
        for i in range(self.num_layers):

            n_in = layer_sizes[i]
            n_out = layer_sizes[i + 1]

            W = np.random.randn(n_out, n_in) * np.sqrt(2.0 / n_in)
            B = np.zeros((n_out, 1))

            self.weights.append(W)
            self.biases.append(B)

    # -----------------------------------------
    # Activation functions
    # -----------------------------------------

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        return (z > 0).astype(float)

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    # -----------------------------------------
    # Forward propagation
    # -----------------------------------------

    def forward(self, X):

        activations = [X]
        z_values = []

        A = X

        for i in range(self.num_layers):

            Z = self.weights[i] @ A + self.biases[i]

            z_values.append(Z)

            # Hidden layers: ReLU
            if i < self.num_layers - 1:
                A = self.relu(Z)

            # Output layer: Sigmoid
            else:
                A = self.sigmoid(Z)

            activations.append(A)

        return activations, z_values

    # -----------------------------------------
    # Binary cross-entropy loss
    # -----------------------------------------

    def calculate_loss(self, Y_pred, Y_true):

        epsilon = 1e-12

        Y_pred = np.clip(
            Y_pred,
            epsilon,
            1.0 - epsilon
        )

        loss = -np.mean(
            Y_true * np.log(Y_pred)
            +
            (1 - Y_true) * np.log(1 - Y_pred)
        )

        return loss

    # -----------------------------------------
    # Backpropagation
    # -----------------------------------------

    def backward(self, Y, activations, z_values):

        batch_size = Y.shape[1]

        dW = [None] * self.num_layers
        dB = [None] * self.num_layers

        # Output layer error
        delta = activations[-1] - Y

        # Calculate gradients backwards
        for i in reversed(range(self.num_layers)):

            dW[i] = (delta @ activations[i].T) / batch_size

            dB[i] = np.mean(
                delta,
                axis=1,
                keepdims=True
            )

            # Propagate error to previous hidden layer
            if i > 0:

                delta = (
                    self.weights[i].T @ delta
                ) * self.relu_derivative(z_values[i - 1])

        return dW, dB

    # -----------------------------------------
    # Update weights and biases
    # -----------------------------------------

    def update_parameters(self, dW, dB):

        for i in range(self.num_layers):

            self.weights[i] -= self.learning_rate * dW[i]

            self.biases[i] -= self.learning_rate * dB[i]

    # -----------------------------------------
    # Training
    # -----------------------------------------

    def train(self, X, Y, epochs=10000, batch_size=4):

        samples = X.shape[1]

        for epoch in range(epochs):

            # Shuffle training samples
            indices = np.random.permutation(samples)

            X_shuffled = X[:, indices]
            Y_shuffled = Y[:, indices]

            # Mini-batch training
            for start in range(0, samples, batch_size):

                end = start + batch_size

                X_batch = X_shuffled[:, start:end]
                Y_batch = Y_shuffled[:, start:end]

                # Forward propagation
                activations, z_values = self.forward(X_batch)

                # Backpropagation
                dW, dB = self.backward(
                    Y_batch,
                    activations,
                    z_values
                )

                # Gradient descent
                self.update_parameters(dW, dB)

            # Display training progress
            if epoch % 500 == 0:

                activations, _ = self.forward(X)

                loss = self.calculate_loss(
                    activations[-1],
                    Y
                )

                print(
                    f"Epoch: {epoch:5d} | Loss: {loss:.6f}"
                )

        print("Training completed.")

    # -----------------------------------------
    # Prediction
    # -----------------------------------------

    def predict(self, X):

        activations, _ = self.forward(X)

        return activations[-1]

    # -----------------------------------------
    # Evaluation
    # -----------------------------------------

    def evaluate(self, X, Y):

        predictions = self.predict(X)

        predicted_classes = (predictions >= 0.5).astype(int)

        accuracy = np.mean(predicted_classes == Y)

        return accuracy


# =================================================
# MAIN PROGRAM
# =================================================

if __name__ == "__main__":

    np.random.seed(42)

    # Architecture: 2 -> 4 -> 6 -> 4 -> 2

    network = DeepNeuralNetwork(
        layer_sizes=[2, 4, 6, 4, 2],
        learning_rate=0.01
    )

    # XOR training dataset
    #
    # Input:
    # 0 0
    # 0 1
    # 1 0
    # 1 1
    #
    # Output 1 = XOR
    # Output 2 = AND

    X = np.array([
        [0, 0, 1, 1],
        [0, 1, 0, 1]
    ], dtype=float)

    Y = np.array([
        [0, 1, 1, 0],
        [0, 0, 0, 1]
    ], dtype=float)

    # Train network

    network.train(
        X,
        Y,
        epochs=10000,
        batch_size=4
    )

    # Evaluate network

    accuracy = network.evaluate(X, Y)

    print("\nAccuracy:", accuracy * 100, "%")

    # Display predictions

    predictions = network.predict(X)

    print("\nPredictions:")

    for i in range(X.shape[1]):

        print(
            f"Input: {X[:, i]} | "
            f"Expected: {Y[:, i]} | "
            f"Predicted: {predictions[:, i].round(4)} | "
            f"Class: {(predictions[:, i] >= 0.5).astype(int)}"
        )
