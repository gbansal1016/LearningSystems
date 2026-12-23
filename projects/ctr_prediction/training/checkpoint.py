import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    path
):
    """
    Save model checkpoint.
    """

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict()

    }

    torch.save(
        checkpoint,
        path
    )


def load_checkpoint(
    model,
    optimizer,
    path,
    device="cpu"
):
    """
    Load model checkpoint.
    """

    checkpoint = torch.load(
        path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    return checkpoint["epoch"]