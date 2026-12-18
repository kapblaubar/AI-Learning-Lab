
"""
AI Learning Lab
Module: config.py
Version: 0.1

PURPOSE
-------
Defines the architecture of our language model.

This file contains configuration settings rather than
the actual neural network or its learned weights.

Separating configuration from implementation allows
us to grow our model as we progress through experiments.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    Configuration blueprint for our language model.
    """

    # Our model's version number.
    version: str = "0.1"

    # Number of unique tokens the model can recognize.
    # Initially, we use 128 standard ASCII characters.
    vocab_size: int = 128

    # Maximum number of tokens the model can consider
    # at any one time when generating a prediction.
    context_length: int = 128

    # Number of numerical values used to represent
    # each individual token inside the neural network.
    embedding_dim: int = 32

    # Number of parallel attention mechanisms.
    # Each head can learn different relationships
    # between tokens.
    num_heads: int = 2

    # Number of transformer processing blocks.
    # Increasing this makes the network deeper.
    num_layers: int = 2

    # Controls the initial random number generation.
    # This allows us to reproduce our experiments.
    random_seed: int = 42


# This section runs only when we execute this file
# directly. It does not run when another file imports it.
if __name__ == "__main__":

    config = ModelConfig()

    print("AI Learning Lab - Model Configuration")
    print("-------------------------------------")

    for name, value in vars(config).items():
        print(f"{name}: {value}")
