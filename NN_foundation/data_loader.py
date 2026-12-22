import numpy as np

def load_mnist(path):
    data = np.load(path)

    X_train = data["x_train"]
    y_train = data["y_train"]
    X_test = data["x_test"]
    y_test = data["y_test"]

    return X_train, y_train, X_test, y_test

def preprocess(X):
    X=X.astype(np.float32)
    X=X/255
    X=X.reshape(X.shape[0],-1)
    return X

def one_hot(y,classes=10):
    encoded=np.zeros((len(y),classes),dtype=np.float32)
    for i in range(len(y)):
        encoded[i,y[i]]=1
    return encoded

def split_data(X, y, val_size=10000, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    X_train = X[train_indices]
    y_train = y[train_indices]
    X_val = X[val_indices]
    y_val = y[val_indices]

    return X_train, y_train, X_val, y_val