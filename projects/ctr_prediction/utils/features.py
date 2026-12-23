"""
Shared feature definitions for the CTR prediction project.
"""

CATEGORICAL_FEATURES = [
    f"C{i}" for i in range(1, 27)
]

NUMERICAL_FEATURES = [
    f"I{i}" for i in range(1, 14)
]

LABEL = "label"

BATCH_SIZE = 1024

LEARNING_RATE = 0.001

RANDOM_SEED = 42