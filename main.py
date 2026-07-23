import flax.nnx as nnx
import tiktoken

from gtp.model import MiniGPT


def main():
    tokenizer = tiktoken.get_encoding("gpt2")

    # determines how large the embedding table needs to be
    vocab_size = tokenizer.n_vocab

    print(f"Vocab size: {vocab_size}")

    model = MiniGPT(
        maxlen=128,
        vocab_size=vocab_size,
        embed_dim=192,
        num_heads=6,
        feed_forward_dim=512,
        num_transformer_blocks=6,
        rngs=nnx.Rngs(0),
    )
    print(vars(model))


if __name__ == "__main__":
    main()
