import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)

    return rmse, mae, mape, r2


def directional_accuracy(y_true, y_pred):
    return np.mean(
        np.sign(y_true[1:] - y_true[:-1]) ==
        np.sign(y_pred[1:] - y_pred[:-1])
    )


def theils_u(y_true, y_pred):
    naive = y_true[:-1]
    rmse_model = np.sqrt(mean_squared_error(y_true[1:], y_pred[1:]))
    rmse_naive = np.sqrt(mean_squared_error(y_true[1:], naive))
    return rmse_model / rmse_naive