
"""
AI Learning Lab
Module: attention.py
Version: 0.1

PURPOSE
-------
Implements multi-head causal self-attention.

Attention allows tokens to incorporate information
from other tokens within the input sequence.

This module introduces:

1. Query, Key and Value projections.
2. Attention scores.
3. Causal masking.
4. Softmax probability distributions.
5. Multiple attention heads.
6. Context-aware token representations.
"""

import math
import torch
import torch.nn as nn

from model.config import ModelConfig


class MultiHeadAttention(nn.Module):
    """
    Multi-head causal self-attention layer.

    INPUT:
        Token and position embeddings.

    OUTPUT:
        Context-aware token representations.

    Input and output have the same dimensions:
        [batch_size, sequence_length, embedding_dim]
    """

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.config = config

        # Number of attention heads.
        self.num_heads = config.num_heads

        # Total embedding dimensions.
        self.embedding_dim = config.embedding_dim

        # Ensure the dimensions can be divided
        # equally between our attention heads.
        if self.embedding_dim % self.num_heads != 0:

            raise ValueError(
                "Embedding dimensions must be divisible "
                "by the number of attention heads."
            )

        # Our current configuration:
        #
        # 32 embedding dimensions / 2 heads
        # = 16 dimensions per head.

        self.head_dim = (
            self.embedding_dim // self.num_heads
        )

        # -----------------------------------------
        # QUERY, KEY AND VALUE PROJECTIONS
        # -----------------------------------------
        #
        # Each projection contains a trainable
        # 32 x 32 weight matrix.
        #
        # These matrices transform our original
        # embeddings into new representations.
        #
        # bias=False keeps our first model simple.

        self.query = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=False
        )

        self.key = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=False
        )

        self.value = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=False
        )

        # Combines the information produced
        # by our individual attention heads.

        self.output = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=False
        )

        # Initialize the four trainable matrices
        # with small random numerical values.

        for layer in [
            self.query,
            self.key,
            self.value,
            self.output
        ]:

            nn.init.normal_(
                layer.weight,
                mean=0.0,
                std=0.02
            )

        # -----------------------------------------
        # CAUSAL MASK
        # -----------------------------------------
        #
        # Prevents tokens from seeing future tokens.
        #
        # Example for four tokens:
        #
        #   1 0 0 0
        #   1 1 0 0
        #   1 1 1 0
        #   1 1 1 1
        #
        # 1 = attention permitted
        # 0 = attention prohibited
        #
        # This is not a trainable parameter.

        mask = torch.tril(
            torch.ones(
                config.context_length,
                config.context_length,
                dtype=torch.bool
            )
        )

        # Register the mask as part of the module,
        # without making it a trainable weight.

        self.register_buffer("causal_mask", mask)

    def forward(self, x, return_attention=False, debug=False):
        """
        Process a sequence of embeddings.

        x:
            Input embedding tensor.

        return_attention:
            When True, also return the attention
            probabilities for inspection.

        debug:
            When True, print intermediate tensors for the
            first sequence in the batch. Does not alter calculations.
        """

        def inspect(label, tensor):
            # Print only the first sequence, without changing the tensor
            # or retaining its computational graph for debugging.
            if debug:
                print(f"\n{label} | shape: {list(tensor.shape)}")
                print(tensor[0].detach())

        inspect("1. Combined embeddings", x)

        batch_size, sequence_length, embedding_dim = (
            x.shape
        )

        if sequence_length > self.config.context_length:

            raise ValueError(
                "Input exceeds the model context length."
            )

        # -----------------------------------------
        # STEP 1: CREATE QUERIES, KEYS AND VALUES
        # -----------------------------------------
        #
        # Apply the three trainable transformations
        # to our incoming embedding vectors.

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        inspect("2a. Query vectors", q)
        inspect("2b. Key vectors", k)
        inspect("2c. Value vectors", v)

        # -----------------------------------------
        # STEP 2: SEPARATE THE ATTENTION HEADS
        # -----------------------------------------
        #
        # Original shape:
        # [batch, sequence, 32]
        #
        # Reshaped:
        # [batch, sequence, 2, 16]
        #
        # Transposed:
        # [batch, 2, sequence, 16]

        q = q.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        # -----------------------------------------
        # STEP 3: CALCULATE ATTENTION SCORES
        # -----------------------------------------
        #
        # Compare each query against each key
        # using matrix multiplication.
        #
        # Divide by the square root of head_dim
        # to keep the scores numerically stable.

        inspect("3a. Query heads", q)
        inspect("3b. Key heads", k)
        inspect("3c. Value heads", v)

        raw_scores = q @ k.transpose(-2, -1)
        inspect("4. Raw attention scores", raw_scores)

        scaled_scores = raw_scores / math.sqrt(self.head_dim)
        inspect("5. Scaled attention scores", scaled_scores)

        # -----------------------------------------
        # STEP 4: APPLY THE CAUSAL MASK
        # -----------------------------------------
        #
        # Future tokens receive negative infinity.
        # Softmax will convert these scores to zero.

        mask = self.causal_mask[
            :sequence_length,
            :sequence_length
        ]

        if debug:
            print("\n6a. Causal mask (1 = allowed, 0 = blocked)")
            print(mask.int())

        masked_scores = scaled_scores.masked_fill(
            ~mask,
            float("-inf")
        )
        inspect("6b. Masked attention scores", masked_scores)

        # -----------------------------------------
        # STEP 5: CONVERT SCORES TO PROBABILITIES
        # -----------------------------------------
        #
        # Softmax converts the scores into
        # numerical values between zero and one.
        #
        # Each row adds up to one.

        attention_weights = torch.softmax(
            masked_scores,
            dim=-1
        )

        # -----------------------------------------
        # STEP 6: APPLY ATTENTION TO THE VALUES
        # -----------------------------------------
        #
        # Calculate a weighted combination of
        # the available value vectors.

        if debug:
            inspect("7. Softmax attention percentages", attention_weights * 100)

        context = attention_weights @ v
        inspect("8. Weighted Value vectors", context)

        # -----------------------------------------
        # STEP 7: RECOMBINE THE ATTENTION HEADS
        # -----------------------------------------
        #
        # Convert back to our original dimensions.

        context = context.transpose(1, 2)

        context = context.reshape(
            batch_size,
            sequence_length,
            embedding_dim
        )

        # Apply the final trainable transformation.

        inspect("9. Recombined attention heads", context)

        output = self.output(context)
        inspect("10. Final attention output", output)

        # Optionally expose the attention weights
        # for our experiments and future web UI.

        if return_attention:

            return output, attention_weights

        return output


# ---------------------------------------------
# STANDALONE TEST
# ---------------------------------------------

if __name__ == "__main__":

    from model.tokenizer import CharacterTokenizer
    from model.embeddings import EmbeddingLayer

    # Load configuration.
    config = ModelConfig()

    # Ensure reproducible random initialization.
    torch.manual_seed(config.random_seed)

    # Initialize our existing components.
    tokenizer = CharacterTokenizer(config)
    embeddings = EmbeddingLayer(config)

    # Initialize our new attention component.
    attention = MultiHeadAttention(config)

    torch.set_printoptions(precision=8, sci_mode=True)

    print("\nAI Learning Lab - Attention Explorer")
    print("=" * 60)

    print("Attention heads:", attention.num_heads)
    print("Dimensions per head:", attention.head_dim)

    # Count the trainable attention parameters.

    parameter_count = sum(
        parameter.numel()
        for parameter in attention.parameters()
        if parameter.requires_grad
    )

    print(
        f"Trainable attention parameters: "
        f"{parameter_count:,}"
    )

    # Request input from the user.

    text = input("\nEnter text to inspect: ")

    if not text:
        raise SystemExit("Please enter some text.")

    # Convert text into token identifiers.

    token_ids = tokenizer.encode(text)

    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long
    )

    print("\nToken IDs:", token_ids)

    # Run our embedding and attention layers.
    # We are inspecting, not training.

    with torch.no_grad():

        x = embeddings(tokens)

        output, weights = attention(
            x,
            return_attention=True,
            debug=True
        )

    print("\nEmbedding shape:", list(x.shape))

    print(
        "Attention weights shape:",
        list(weights.shape)
    )

    print(
        "Attention output shape:",
        list(output.shape)
    )

    # Display the attention probabilities
    # for each individual attention head.

    for head in range(config.num_heads):

        print(f"\nATTENTION HEAD {head + 1}")
        print("=" * 60)

        # Column headings show token positions.

        print(
            " " * 10
            + "".join(
                f"{i:>8}"
                for i in range(len(token_ids))
            )
        )

        for i, character in enumerate(text):

            label = f"{i}:{character!r}"

            # Convert probabilities to percentages.

            percentages = [
                f"{value.item() * 100:7.2f}%"
                for value in weights[0, head, i]
            ]

            print(
                f"{label:>10}"
                + "".join(percentages)
            )

    print("\nExperiment complete.")
