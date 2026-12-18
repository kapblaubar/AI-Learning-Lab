
"""
AI Learning Lab
Module: embeddings.py
Version: 0.1

PURPOSE
-------
Converts numerical token identifiers into trainable
mathematical representations.

This module introduces the first trainable parameters
of our artificial intelligence.

It contains two embedding matrices:

1. Token embeddings:
   Represent the identity of each token.

2. Position embeddings:
   Represent the location of each token in a sequence.

DEPENDENCIES
------------
torch:
    Provides mathematical operations and tensors.

torch.nn:
    Provides neural network components.

model.config:
    Provides our model architecture settings.

model.tokenizer:
    Used in our standalone test to convert text
    into numerical token identifiers.
"""

import torch
import torch.nn as nn

from model.config import ModelConfig
from model.tokenizer import CharacterTokenizer


class EmbeddingLayer(nn.Module):
    """
    Creates and combines token and position embeddings.

    Inheriting from nn.Module allows PyTorch to recognize
    and manage our trainable neural network parameters.
    """

    def __init__(self, config: ModelConfig):

        # Initialize the parent PyTorch class.
        super().__init__()

        # Retain our central configuration.
        self.config = config

        # ---------------------------------------------
        # TOKEN EMBEDDING MATRIX
        # ---------------------------------------------
        #
        # One row for every token in our vocabulary.
        # One column for every embedding dimension.
        #
        # Current dimensions: 128 rows x 32 columns.
        #
        # Each row contains the trainable representation
        # of a particular token.

        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim
        )

        # ---------------------------------------------
        # POSITION EMBEDDING MATRIX
        # ---------------------------------------------
        #
        # One row for every possible position within
        # our model's context window.
        #
        # Current dimensions: 128 rows x 32 columns.

        self.position_embedding = nn.Embedding(
            num_embeddings=config.context_length,
            embedding_dim=config.embedding_dim
        )

        # ---------------------------------------------
        # INITIALIZE OUR WEIGHTS
        # ---------------------------------------------
        #
        # Populate both matrices with small random
        # numerical values.
        #
        # Mean = 0.0:
        #     Values are centered around zero.
        #
        # Standard deviation = 0.02:
        #     Most values will be relatively small.
        #
        # These values do not contain learned knowledge.

        nn.init.normal_(
            self.token_embedding.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.normal_(
            self.position_embedding.weight,
            mean=0.0,
            std=0.02
        )

    def forward(self, tokens):
        """
        Convert token IDs into combined embeddings.

        INPUT
        -----
        A tensor containing numerical token identifiers.

        Example:
            [[107, 101, 101, 112]]

        OUTPUT
        ------
        A tensor containing one embedding vector
        for every input token.

        Output dimensions:
            Batch size
            Sequence length
            Embedding dimensions
        """

        # Extract the dimensions of our input.
        #
        # Batch size:
        #     Number of sequences being processed.
        #
        # Sequence length:
        #     Number of tokens in each sequence.

        batch_size, sequence_length = tokens.shape

        # Prevent input from exceeding our model's
        # configured context window.
        if sequence_length > self.config.context_length:

            raise ValueError(
                "Input exceeds the model context length."
            )

        # Look up the embedding vector associated
        # with every token identifier.
        token_vectors = self.token_embedding(tokens)

        # Generate a numerical identifier for every
        # position in the sequence.
        #
        # Example for "keep":
        #     [0, 1, 2, 3]

        positions = torch.arange(
            sequence_length,
            device=tokens.device
        )

        # Look up the embedding vector associated
        # with every position.
        position_vectors = self.position_embedding(
            positions
        )

        # Combine token identity and position.
        #
        # PyTorch automatically applies the position
        # vectors to every sequence in the batch.
        combined_vectors = (
            token_vectors + position_vectors
        )

        # Return the combined numerical representations.
        return combined_vectors


# -----------------------------------------------------
# STANDALONE TEST
# -----------------------------------------------------
#
# This section allows us to inspect our embedding layer
# without needing the rest of the language model.
#

if __name__ == "__main__":

    # Load our model configuration.
    config = ModelConfig()

    # Set the random seed so that our initial weights
    # are reproducible when we repeat this experiment.
    torch.manual_seed(config.random_seed)

    # Create our tokenizer.
    tokenizer = CharacterTokenizer(config)

    # Create our first trainable neural network layer.
    embeddings = EmbeddingLayer(config)

    print("\nAI Learning Lab - Embedding Explorer")
    print("=" * 60)

    # Display the dimensions of our matrices.
    print(
        "\nToken embedding matrix:",
        list(embeddings.token_embedding.weight.shape)
    )

    print(
        "Position embedding matrix:",
        list(embeddings.position_embedding.weight.shape)
    )

    # Count all trainable parameters.
    parameter_count = sum(
        parameter.numel()
        for parameter in embeddings.parameters()
        if parameter.requires_grad
    )

    print(f"Trainable parameters: {parameter_count:,}")

    # Ask the user for text rather than hardcoding it.
    text = input("\nEnter text to inspect: ")

    # Validate the input before processing it.
    if not text:
        raise SystemExit("Please enter some text.")

    # Convert the text into numerical identifiers.
    token_ids = tokenizer.encode(text)

    print(f"\nToken IDs: {token_ids}")

    # Convert our Python list into a PyTorch tensor.
    #
    # The outer list creates a batch containing
    # one input sequence.
    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    # We are inspecting the model, not training it.
    # Disable gradient tracking for this experiment.
    with torch.no_grad():

        # Retrieve token embeddings independently.
        token_vectors = embeddings.token_embedding(
            tokens
        )

        # Retrieve position embeddings independently.
        positions = torch.arange(len(token_ids))

        position_vectors = embeddings.position_embedding(
            positions
        )

        # Run the complete embedding layer.
        combined_vectors = embeddings(tokens)

    print("\nEMBEDDING OUTPUT")
    print("=" * 60)

    # Inspect every character in the input.
    for position, token_id in enumerate(token_ids):

        character = tokenizer.decode([token_id])

        print(f"\nCharacter: {character!r}")
        print(f"Token ID: {token_id}")
        print(f"Position: {position}")

        # Display the first four values from each
        # vector to keep the output readable.
        #
        # All 32 values exist inside the tensor.

        print(
            "Token embedding:   ",
            token_vectors[0, position, :4].tolist()
        )

        print(
            "Position embedding:",
            position_vectors[position, :4].tolist()
        )

        print(
            "Combined embedding:",
            combined_vectors[0, position, :4].tolist()
        )

        print("-" * 60)

    print(
        "\nFinal output shape:",
        list(combined_vectors.shape)
    )

    print("\nExperiment complete.")
