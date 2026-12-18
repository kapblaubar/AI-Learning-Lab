
"""
AI Learning Lab
Module: tokenizer.py
Version: 0.1

PURPOSE
-------
Translates human-readable text into numerical tokens
that our neural network can process.

It also converts numerical tokens back into text.

DEPENDENCIES
------------
model.config:
    Provides the vocabulary size for our model.

IMPORTANT
---------
The tokenizer does not learn or contain trainable weights.

It provides a consistent mapping between characters
and numerical identifiers.

Our initial implementation uses ASCII characters.
"""


from model.config import ModelConfig


class CharacterTokenizer:
    """
    A simple character-based tokenizer.

    Each individual character is represented by
    a single numerical token.
    """

    def __init__(self, config: ModelConfig):
        """
        Initialize the tokenizer using our central
        model configuration.

        Parameters
        ----------
        config:
            The configuration object defining our model.
        """

        # Obtain the vocabulary size from config.py.
        self.vocab_size = config.vocab_size

        # This tokenizer currently supports ASCII only.
        # Changing the vocabulary size beyond 128 requires
        # us to redesign the tokenizer.
        if not 1 <= self.vocab_size <= 128:
            raise ValueError(
                "ASCII vocabulary must be between 1 and 128."
            )

        # Create a dictionary mapping characters to IDs.
        #
        # Example:
        # {
        #     "A": 65,
        #     "B": 66,
        #     "C": 67
        # }
        self.char_to_id = {
            chr(i): i
            for i in range(self.vocab_size)
        }

        # Create the reverse dictionary.
        #
        # Example:
        # {
        #     65: "A",
        #     66: "B",
        #     67: "C"
        # }
        self.id_to_char = {
            i: chr(i)
            for i in range(self.vocab_size)
        }

    def encode(self, text: str) -> list[int]:
        """
        Convert a string into numerical tokens.

        Parameters
        ----------
        text:
            The human-readable input.

        Returns
        -------
        A list of integer token IDs.

        Example:
            "If" becomes [73, 102]
        """

        tokens = []

        # Process each character individually.
        for character in text:

            # Check that the character exists in
            # our supported vocabulary.
            if character not in self.char_to_id:

                raise ValueError(
                    f"Unsupported character: {character!r}"
                )

            # Look up the numerical ID and add it
            # to our output sequence.
            token_id = self.char_to_id[character]

            tokens.append(token_id)

        return tokens

    def decode(self, tokens: list[int]) -> str:
        """
        Convert numerical tokens back into text.

        Parameters
        ----------
        tokens:
            A list of integer token IDs.

        Returns
        -------
        A human-readable string.

        Example:
            [73, 102] becomes "If"
        """

        characters = []

        for token_id in tokens:

            # Ensure the token exists in our vocabulary.
            if token_id not in self.id_to_char:

                raise ValueError(
                    f"Invalid token ID: {token_id}"
                )

            characters.append(
                self.id_to_char[token_id]
            )

        # Join all individual characters into a string.
        return "".join(characters)

    def get_vocabulary(self) -> dict[str, int]:
        """
        Return a copy of the tokenizer's vocabulary.

        This will eventually allow our web interface
        to display all supported characters and IDs.
        """

        return self.char_to_id.copy()


# -----------------------------------------------------
# STANDALONE TEST
# -----------------------------------------------------
#
# This section executes only when we run this module
# directly. It does not execute when another Python
# module imports CharacterTokenizer.
#

if __name__ == "__main__":

    # Load our central model configuration.
    config = ModelConfig()

    # Pass the configuration into our tokenizer.
    tokenizer = CharacterTokenizer(config)

    # Define our first test input.
    sample_text = "If you can keep your head"

    # Convert the text into numerical tokens.
    encoded = tokenizer.encode(sample_text)

    # Convert the tokens back into text.
    decoded = tokenizer.decode(encoded)

    print("AI Learning Lab - Tokenizer Test")
    print("--------------------------------")

    print(f"Vocabulary size: {tokenizer.vocab_size}")

    print(f"\nOriginal text: {sample_text}")

    print(f"\nEncoded tokens: {encoded}")

    print(f"\nDecoded text: {decoded}")

    print(f"\nNumber of tokens: {len(encoded)}")

    # Verify that encoding and decoding preserves
    # the original text exactly.
    assert sample_text == decoded

    print("\nRound-trip test: PASSED")

    # Display the vocabulary for inspection.
    print("\nVOCABULARY")
    print("--------------------------------")

    for character, token_id in (
        tokenizer.get_vocabulary().items()
    ):

        # repr() displays invisible control characters
        # such as tabs and line breaks safely.
        print(f"{token_id:3} : {character!r}")
