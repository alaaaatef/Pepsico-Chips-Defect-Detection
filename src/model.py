import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_model(num_classes=2):
    """
    Build an EfficientNet-B0 model for binary classification.

    Args:
        num_classes (int): Number of output classes.

    Returns:
        torch.nn.Module: Modified EfficientNet-B0 model.
    """

    # Load pretrained EfficientNet-B0 weights
    model = efficientnet_b0(
        weights=EfficientNet_B0_Weights.DEFAULT
    )

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the last feature block
    for param in model.features[8].parameters():
        param.requires_grad = True

    # Get the number of input features of the classifier
    in_features = model.classifier[1].in_features

    # Replace the original classifier with a new one
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )

    return model