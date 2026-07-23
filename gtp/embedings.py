# convert text token into embeddings that the LLM can understand

import flax.nnx as nnx
import jax.numpy as jnp


class TokenAndPositionEmbedding(nnx.Module):
    def __init__(self, maxlen, vocab_size, embed_dim, *, rngs):
        # token embeddings for the input tokens
        self.token_emb = nnx.Embed(vocab_size, embed_dim, rngs=rngs)

        # token for the position of each token in the sequence
        # this tells the model(transformer) the position and order of each token in the sequence
        self.pos_emb = nnx.Embed(maxlen, embed_dim, rngs=rngs)

    def __call__(self, x):
        seq_len = x.shape[1]
        positions = jnp.arange(seq_len)[None, :]
        return self.token_emb(x) + self.pos_emb(positions)
