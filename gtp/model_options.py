import flax.nnx as nnx
import tiktoken

TOKENIZER = tiktoken.get_encoding("gpt2")

# determines how large the embedding table needs to be
VOCABULARY_SIZE = TOKENIZER.n_vocab

MAX_LEN = 128

EMBEDING_DIMENSION = 192

NUMBER_HEADS = 6

FEED_FORWARD_DIMENSION = 512

NUMBER_TRANSFORMER_BLOCK = 6

RINGS = nnx.Rngs(0)
