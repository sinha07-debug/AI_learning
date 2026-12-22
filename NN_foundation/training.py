import numpy as np

def update_parameters(net, dW, db, learning_rate):
    for i in range(len(net.weights)):
        net.weights[i] -= learning_rate * dW[i]
        net.biases[i] -= learning_rate * db[i]


def train(net, X_train, y_train, X_val, y_val,
          epochs=10, batch_size=32, learning_rate=1.0, seed=42):

    rng = np.random.default_rng(seed)

    N = len(X_train)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):

        indices = rng.permutation(N)

        for start in range(0, N, batch_size):

            batch_indices = indices[start:start + batch_size]

            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            dW, db = net.backprop(X_batch, y_batch)
            update_parameters(net, dW, db, learning_rate)

        # Calculate training metrics
        train_output = net.feedforward(X_train)
        train_loss = net.compute_loss(train_output, y_train)
        train_accuracy = np.mean(
            np.argmax(train_output, axis=1) ==
            np.argmax(y_train, axis=1)
        )

        # Calculate validation metrics
        val_output = net.feedforward(X_val)
        val_loss = net.compute_loss(val_output, y_val)
        val_accuracy = np.mean(
            np.argmax(val_output, axis=1) ==
            np.argmax(y_val, axis=1)
        )

        # Store results
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        # Display progress
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2%} | "
            f"Val Acc: {val_accuracy:.2%}"
        )

    return history