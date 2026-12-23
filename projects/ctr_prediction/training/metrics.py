import torch


def binary_accuracy(predictions, labels):
    """
    Compute binary classification accuracy.
    """

    predicted = (predictions >= 0.5).float()

    correct = (predicted == labels).float()

    return correct.mean().item()