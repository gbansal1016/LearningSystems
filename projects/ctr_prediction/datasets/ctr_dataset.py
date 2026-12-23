import numpy as np
import torch

from torch.utils.data import Dataset

from utils.features import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    LABEL
)


class CTRDataset(Dataset):
    """
    PyTorch Dataset for the Criteo CTR dataset.
    """

    def __init__(self, dataframe):

        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        categorical = {}

        for feature in CATEGORICAL_FEATURES:

            categorical[feature] = torch.tensor(
                row[feature],
                dtype=torch.long
            )

        numerical = torch.tensor(
            row[NUMERICAL_FEATURES].values.astype(np.float32),
            dtype=torch.float32
        )

        label = torch.tensor(
            row[LABEL],
            dtype=torch.float32
        )

        return (
            categorical,
            numerical,
            label
        )