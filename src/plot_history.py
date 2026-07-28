import matplotlib.pyplot as plt

def plot_history(
    train_losses,
    validation_losses,
    train_accuracies,
    validation_accuracies
):

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(14, 6))

    # -----------------------------
    # Loss Curve
    # -----------------------------
    plt.subplot(1, 2, 1)

    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, validation_losses, label="Validation Loss")

    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    # -----------------------------
    # Accuracy Curve
    # -----------------------------
    plt.subplot(1, 2, 2)

    plt.plot(epochs, train_accuracies, label="Train Accuracy")
    plt.plot(epochs, validation_accuracies, label="Validation Accuracy")

    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig("training_history.png", dpi=300)

    plt.show()