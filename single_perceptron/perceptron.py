import numpy as np


class Perceptron:

    def __init__(self, input_size, learning_rate=0.1, max_epochs=1000):

        self.input_size = input_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs

        # Initialize weights and bias
        self.weights = np.zeros(input_size)
        self.bias = 0.0

        self.errors_per_epoch = []

    # --------------------------------------------------
    # 1. Weighted sum
    # --------------------------------------------------

    def weighted_sum(self, x):

        return np.dot(self.weights, x) + self.bias

    # --------------------------------------------------
    # 2. Activation function (Binary Step)
    # --------------------------------------------------

    def activation(self, z):

        return 1 if z > 0 else 0

    # --------------------------------------------------
    # 3. Prediction
    # --------------------------------------------------

    def predict(self, x):

        z = self.weighted_sum(x)

        return self.activation(z)

    # --------------------------------------------------
    # 4. Training algorithm
    # --------------------------------------------------

    def train(self, X, y):

        for epoch in range(self.max_epochs):

            total_errors = 0

            for x, target in zip(X, y):

                # Calculate weighted sum
                z = self.weighted_sum(x)

                # Calculate prediction
                prediction = self.activation(z)

                # Calculate error
                error = target - prediction

                # Update weights
                self.weights += (
                    self.learning_rate * error * x
                )

                # Update bias
                self.bias += self.learning_rate * error

                if error != 0:
                    total_errors += 1

            self.errors_per_epoch.append(total_errors)

            # Stop if all samples are classified correctly
            if total_errors == 0:

                print(f"Training completed at epoch {epoch + 1}")
                break

        else:
            print("Maximum epochs reached.")

        print("Final weights:", self.weights)
        print("Final bias:", self.bias)

    # --------------------------------------------------
    # 5. Evaluation
    # --------------------------------------------------

    def evaluate(self, X, y):

        predictions = np.array([
            self.predict(x) for x in X
        ])

        accuracy = np.mean(predictions == y) * 100

        print("\nEvaluation:")
        print("Expected:  ", y)
        print("Predicted: ", predictions)
        print(f"Accuracy:  {accuracy:.2f}%")

        return accuracy


# ======================================================
# MAIN PROGRAM
# ======================================================

if __name__ == "__main__":

    # Training dataset: AND logic gate

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    y = np.array([0, 0, 0, 1])

    # Create perceptron
    nn = Perceptron(
        input_size=2,
        learning_rate=0.1,
        max_epochs=1000
    )

    # Train neural network
    nn.train(X, y)

    # Evaluate neural network
    nn.evaluate(X, y)

    # Test individual predictions
    print("\nIndividual predictions:")

    test_data = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ]

    for x in test_data:

        result = nn.predict(np.array(x))

        print(f"Input: {x} -> Output: {result}")
