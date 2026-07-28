from plot_history import plot_history

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from dataset import ChipsDataset
from transforms import (
    get_train_transforms,
    get_val_test_transforms,
)

from model import build_model
from engine import train_one_epoch, validate
# =====================================

# Configuration

# =====================================



BATCH_SIZE = 32

NUM_EPOCHS = 20

LEARNING_RATE = 1e-4

RANDOM_STATE = 42



DEVICE = torch.device(

    "cuda" if torch.cuda.is_available() else "cpu"

)



print(f"Using device: {DEVICE}")





# =====================================

# Load Dataset

# =====================================



full_dataset = ChipsDataset(

    root_dir="data/Train",

    transform=get_train_transforms()

)



labels = [

    sample["label"]

    for sample in full_dataset.samples

]





# =====================================

# Train / Validation Split

# =====================================



train_indices, val_indices = train_test_split(

    range(len(full_dataset)),

    test_size=0.2,

    stratify=labels,

    random_state=RANDOM_STATE

)





train_dataset = Subset(

    full_dataset,

    train_indices

)



validation_dataset = ChipsDataset(

    root_dir="data/Train",

    transform=get_val_test_transforms()

)



validation_dataset = Subset(

    validation_dataset,

    val_indices

)



test_dataset = ChipsDataset(

    root_dir="data/Test",

    transform=get_val_test_transforms()

)





# =====================================

# DataLoaders

# =====================================



train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True

)



validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False

)



test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False

)





print(f"Train Images      : {len(train_dataset)}")

print(f"Validation Images : {len(validation_dataset)}")

print(f"Test Images       : {len(test_dataset)}")





# =====================================

# Model

# =====================================



model = build_model(

    num_classes=2

)



model.to(DEVICE)





# =====================================

# Loss Function

# =====================================



criterion = nn.CrossEntropyLoss()





# =====================================

# Optimizer

# =====================================



optimizer = optim.Adam(

    filter(

        lambda p: p.requires_grad,

        model.parameters()

    ),

    lr=LEARNING_RATE

)

# =====================================

# Learning Rate Scheduler

# =====================================



scheduler = optim.lr_scheduler.ReduceLROnPlateau(

    optimizer=optimizer,

    mode="max",

    factor=0.5,

    patience=2,

    min_lr=1e-6

) 

# =====================================

# Training History

# Store metrics for plotting and analysis

# =====================================



train_losses = []

validation_losses = []



train_accuracies = []

validation_accuracies = []







# =====================================

# Training Loop

# =====================================



best_validation_accuracy = 0.0



# =====================================

# Early Stopping Configuration

# =====================================



patience = 5

epochs_without_improvement = 0



for epoch in range(NUM_EPOCHS):



    print("=" * 50)

    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")

    print("=" * 50)



    # -----------------------------

    # Train for one epoch

    # -----------------------------

    train_loss, train_accuracy = train_one_epoch(

        model,

        train_loader,

        criterion,

        optimizer,

        DEVICE

    )



    # -----------------------------

    # Validate the model

    # -----------------------------

    validation_loss, validation_accuracy = validate(

        model,

        validation_loader,

        criterion,

        DEVICE

    )



    # Update learning rate scheduler

    scheduler.step(validation_accuracy)



    # -----------------------------

    # Save metrics for plotting

    # -----------------------------

    train_losses.append(train_loss)

    validation_losses.append(validation_loss)



    train_accuracies.append(train_accuracy)

    validation_accuracies.append(validation_accuracy)



    # -----------------------------

    # Print current results

    # -----------------------------

    print(f"Train Loss           : {train_loss:.4f}")

    print(f"Train Accuracy       : {train_accuracy:.4f}")



    print(f"Validation Loss      : {validation_loss:.4f}")

    print(f"Validation Accuracy  : {validation_accuracy:.4f}")



    current_lr = optimizer.param_groups[0]["lr"]

    print(f"Learning Rate        : {current_lr:.6f}")



    # -----------------------------

    # Save the best model

    # -----------------------------

    if validation_accuracy > best_validation_accuracy:



        best_validation_accuracy = validation_accuracy



        epochs_without_improvement = 0



        torch.save(

            model.state_dict(),

            "best_model.pth"

        )



        print("Best model saved.")



    else:



        epochs_without_improvement += 1



        print(

            f"No improvement for {epochs_without_improvement} epoch(s)."

        )



   # -----------------------------
# Early Stopping
# -----------------------------

if epochs_without_improvement >= patience:

    print("=" * 50)
    print("Early stopping triggered.")
    print("=" * 50)

    break
# =====================================
# Training Finished
# =====================================

print("Finished Training")

print("=" * 50)
print(f"Best Validation Accuracy: {best_validation_accuracy:.4f}")
print("=" * 50)


# =====================================
# Plot Training History
# =====================================

print("Plotting...")

plot_history(
    train_losses,
    validation_losses,
    train_accuracies,
    validation_accuracies
)

print("Done")


# =====================================
# Save Final Model
# =====================================

torch.save(
    model.state_dict(),
    "last_model.pth"
)

print("Final model saved.")