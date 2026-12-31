
import numpy as np


class SoftmaxLogisticRegression:

    def __init__(
        self,
        learning_rate=0.5,
        epochs=300,
        regularization=0.01
    ):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.regularization = regularization

        self.weights = None
        self.bias = None
        self.classes = None
        self.loss_history = []

    # Calculate Softmax probabilities
    def softmax(self, scores):

        scores = scores - np.max(
            scores, axis=1, keepdims=True
        )

        exp_scores = np.exp(scores)

        return exp_scores / np.sum(
            exp_scores, axis=1, keepdims=True
        )

    # Train the model
    def fit(self, X, y):

        self.classes = np.array(
            ["negative", "neutral", "positive"]
        )

        y = np.asarray(y)

        n_samples, n_features = X.shape
        n_classes = len(self.classes)

        # Initialize model parameters
        self.weights = np.zeros(
            (n_features, n_classes)
        )

        self.bias = np.zeros(n_classes)

        # Convert labels into numerical indices
        y_indices = np.array([
            np.where(self.classes == label)[0][0]
            for label in y
        ])

        # One-hot encoding
        y_one_hot = np.eye(n_classes)[y_indices]

        # Balance the influence of each class
        class_counts = np.bincount(
            y_indices, minlength=n_classes
        )

        class_weights = n_samples / (
            n_classes * class_counts
        )

        sample_weights = class_weights[y_indices]

        sample_weights = (
            sample_weights / np.mean(sample_weights)
        )

        # Gradient descent
        for epoch in range(self.epochs):

            scores = X @ self.weights + self.bias

            probabilities = self.softmax(scores)

            errors = probabilities - y_one_hot

            errors *= sample_weights[:, np.newaxis]

            # Calculate gradients
            weight_gradient = (
                X.T @ errors
            ) / n_samples

            bias_gradient = np.mean(errors, axis=0)

            weight_gradient += (
                self.regularization * self.weights
            )

            # Update parameters
            self.weights -= (
                self.learning_rate * weight_gradient
            )

            self.bias -= (
                self.learning_rate * bias_gradient
            )

            # Calculate loss for monitoring
            if epoch % 25 == 0:

                probabilities = np.clip(
                    probabilities, 1e-12, 1.0
                )

                loss = -np.mean(
                    sample_weights *
                    np.log(probabilities[
                        np.arange(n_samples),
                        y_indices
                    ])
                )

                loss += (
                    self.regularization / 2
                ) * np.sum(self.weights ** 2)

                self.loss_history.append(loss)

                print(
                    f"Epoch {epoch}: Loss = {loss:.4f}"
                )

        return self

    # Predict class probabilities
    def predict_proba(self, X):

        scores = X @ self.weights + self.bias

        return self.softmax(scores)

    # Predict sentiment labels
    def predict(self, X):

        probabilities = self.predict_proba(X)

        predictions = np.argmax(
            probabilities, axis=1
        )

        return self.classes[predictions]
