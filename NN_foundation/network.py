import numpy as np

class Network:
    def __init__(self, layers, seed=42, activation="sigmoid"):
        self.layers = layers
        self.num_layers = len(layers)
        self.activation = activation

        self.initialize_parameters(seed)

    def initialize_parameters(self, seed):
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []

        for i in range(self.num_layers - 1):

            n_in = self.layers[i]
            n_out = self.layers[i + 1]

            std = np.sqrt(2 / (n_in + n_out))
            W = rng.normal(0, std, size=(n_in, n_out))
            W = W.astype(np.float32)
            b = np.zeros((1, n_out), dtype=np.float32)

            self.weights.append(W)
            self.biases.append(b)

    def summary(self):
        print("Network Architecture:", self.layers)
        print("Total Layers:", self.num_layers)
        total_params = 0
        for i in range(self.num_layers - 1):
            W = self.weights[i]
            b = self.biases[i]
            params = W.size + b.size
            total_params += params

            print(f"\nLayer {i + 1}")
            print("Weight Shape:", W.shape)
            print("Bias Shape:", b.shape)
            print("Parameters:", params)

        print("\nTotal Trainable Parameters:", total_params)

    def sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))

    def activate(self, Z):
        if self.activation == "sigmoid":
            return self.sigmoid(Z)
        elif self.activation == "tanh":
            return np.tanh(Z)
        elif self.activation == "relu":
            return np.maximum(0, Z)
        else:
            raise ValueError("Unknown activation function")


    def activation_derivative(self, A):
        if self.activation == "sigmoid":
            return A * (1 - A)
        elif self.activation == "tanh":
            return 1 - A**2
        elif self.activation == "relu":
            return (A > 0).astype(np.float32)
        else:
            raise ValueError("Unknown activation function")

    
    def feedforward(self, X, return_cache=False):
        A = X
        activations = [X]
        weighted_inputs = []

        for i in range(self.num_layers - 1):
            W = self.weights[i]
            b = self.biases[i]
            Z = A @ W + b
            if i == len(self.weights) - 1:
                A = self.sigmoid(Z)
            else:
                A = self.activate(Z)
            weighted_inputs.append(Z)
            activations.append(A)

        if return_cache:
            return A, activations, weighted_inputs
        return A

    def predict(self, X):
        output = self.feedforward(X)
        predictions = np.argmax(output, axis=1)
        return predictions

    def compute_loss(self, output, y):
        error = output - y
        loss = np.sum(error ** 2) / (2 * len(y))

        return loss

    def backprop(self, X, y):
        N = len(X)

        output, activations, weighted_inputs = self.feedforward(
            X, return_cache=True
        )
        dW = [None] * len(self.weights)
        db = [None] * len(self.biases)
        delta = (output - y) * output * (1 - output)

        for i in reversed(range(len(self.weights))):
            A_prev = activations[i]

            dW[i] = A_prev.T @ delta / N
            db[i] = np.mean(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * self.activation_derivative(A_prev)
        return dW, db

    
    def save(self, path):

        parameters = {
            "layers": np.array(self.layers)
        }

        for i in range(len(self.weights)):

            parameters[f"W{i}"] = self.weights[i]
            parameters[f"b{i}"] = self.biases[i]

        np.savez(path, **parameters)

    @classmethod
    def load(cls, path):

        with np.load(path, allow_pickle=False) as data:

            layers = data["layers"].tolist()

            net = cls(layers)

            for i in range(len(net.weights)):

                net.weights[i] = data[f"W{i}"]
                net.biases[i] = data[f"b{i}"]

        return net