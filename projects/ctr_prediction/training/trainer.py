import torch


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device="cpu"
):
    """
    Train the model for one epoch.

    Returns
    -------
    float
        Average training loss.
    """

    model.train()

    running_loss = 0.0

    total_batches = 0

    for categorical, numerical, labels in dataloader:

        # Move tensors to device
        categorical = {
            feature: tensor.to(device)
            for feature, tensor in categorical.items()
        }

        numerical = numerical.to(device)

        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()

        predictions = model(
            categorical,
            numerical
        )

        loss = criterion(
            predictions,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        total_batches += 1

    return running_loss / total_batches