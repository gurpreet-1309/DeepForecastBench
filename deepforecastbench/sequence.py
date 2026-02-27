import numpy as np

def create_sequences(data, target_col, window=30):
    X, y = [], []
    target_idx = data.columns.get_loc(target_col)

    for i in range(window, len(data)):
        X.append(data.iloc[i-window:i].values)
        y.append(data.iloc[i, target_idx])

    return np.array(X), np.array(y)