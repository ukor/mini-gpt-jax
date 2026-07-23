import tiktoken

from gtp.model import MiniGPT
from gtp.model_options import (
    EMBEDING_DIMENSION,
    FEED_FORWARD_DIMENSION,
    MAX_LEN,
    NUMBER_HEADS,
    NUMBER_TRANSFORMER_BLOCK,
    RINGS,
    VOCABULARY_SIZE,
)


def main():
    tokenizer = tiktoken.get_encoding("gpt2")

    # determines how large the embedding table needs to be
    vocab_size = tokenizer.n_vocab

    print(f"Vocab size: {vocab_size}")

    model = MiniGPT(
        maxlen=MAX_LEN,
        vocab_size=VOCABULARY_SIZE,
        embed_dim=EMBEDING_DIMENSION,
        num_heads=NUMBER_HEADS,
        feed_forward_dim=FEED_FORWARD_DIMENSION,
        num_transformer_blocks=NUMBER_TRANSFORMER_BLOCK,
        rngs=RINGS,
    )
    print(vars(model))


if __name__ == "__main__":
    main()
