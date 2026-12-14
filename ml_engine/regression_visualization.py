import matplotlib.pyplot as plt

def actual_vs_predicted(y_true, predictions):
    fig, ax = plt.subplots()
    ax.scatter(y_true, predictions, alpha=0.65)
    low = min(float(min(y_true)), float(min(predictions)))
    high = max(float(max(y_true)), float(max(predictions)))
    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title("Actual vs Predicted")
    return fig

def residual_plot(y_true, predictions):
    residuals = y_true - predictions
    fig, ax = plt.subplots()
    ax.scatter(predictions, residuals, alpha=0.65)
    ax.axhline(0, linestyle="--")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residual Plot")
    return fig
