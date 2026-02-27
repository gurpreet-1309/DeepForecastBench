import matplotlib.pyplot as plt

def plot_predictions(y_true, predictions):
    plt.figure(figsize=(14,6))
    plt.plot(y_true, label="Actual", linewidth=2)

    for name, pred in predictions.items():
        plt.plot(pred, label=name)

    plt.legend()
    plt.show()