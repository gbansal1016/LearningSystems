import torch
import torch.nn as nn

CATEGORICAL_FEATURES = [f"C{i}" for i in range(1, 27)]
NUMERICAL_FEATURES = [f"I{i}" for i in range(1, 14)]

class CTRModel(nn.Module):

    def __init__(self, design_df):

        super().__init__()

        self.embedding_tables = nn.ModuleDict()

        total_embedding_dim = 0

        for _, row in design_df.iterrows():

            feature = row["Feature"]

            cardinality = int(row["Cardinality"])

            embedding_dim = int(row["Embedding Dimension"])

            self.embedding_tables[feature] = nn.Embedding(
                num_embeddings=cardinality,
                embedding_dim=embedding_dim
            )

            total_embedding_dim += embedding_dim

        input_dimension = total_embedding_dim + len(NUMERICAL_FEATURES)

        self.fc1 = nn.Linear(input_dimension,256)

        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(256,128)

        self.relu2 = nn.ReLU()

        self.fc3 = nn.Linear(128,64)

        self.relu3 = nn.ReLU()

        self.output = nn.Linear(64,1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, categorical_tensor_dict, numerical_tensor,return_intermediate=False):
        embedding_vectors = []

        for feature in CATEGORICAL_FEATURES:

            vectors = self.embedding_tables[feature](
                categorical_tensor_dict[feature]
            )

            embedding_vectors.append(vectors)

        all_embeddings = torch.cat(
            embedding_vectors,
            dim=1
        )

        model_input = torch.cat(
        [
            all_embeddings,
            numerical_tensor
        ],
        dim=1
        )

        fc1 = self.fc1(model_input)
        relu1 = self.relu1(fc1)

        fc2 = self.fc2(relu1)
        relu2 = self.relu2(fc2)

        fc3 = self.fc3(relu2)
        relu3 = self.relu3(fc3)

        logits = self.output(relu3)

        predictions = self.sigmoid(logits)

        if return_intermediate:

            return {

                "embeddings": all_embeddings,

                "mod    el_input": model_input,

                "fc1": fc1,

                "relu1": relu1,

                "fc2": fc2,

                "relu2": relu2,

                "fc3": fc3,

                "relu3": relu3,

                "logits": logits,

                "predictions": predictions

            }

        return predictions