import torch


def validate(
    model,
    dataloader,
    criterion,
    device="cpu"
):
    """
    Evaluate the model on the validation dataset.
    """

    model.eval()

    running_loss = 0.0

    total_batches = 0

    with torch.no_grad():

        for categorical, numerical, labels in dataloader:

            categorical = {
                feature: tensor.to(device)
                for feature, tensor in categorical.items()
            }

            numerical = numerical.to(device)

            labels = labels.to(device).unsqueeze(1)

            predictions = model(
                categorical,
                numerical
            )

            loss = criterion(
                predictions,
                labels
            )

            running_loss += loss.item()

            total_batches += 1

    return running_loss / total_batches