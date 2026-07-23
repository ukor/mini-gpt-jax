A miniature, simplified version of Generative Pre-trained Transformer(GPT) using JAX and the `flax.nnx` library.


The model is trained from the substract of short stories from the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories).

## Architecture 

- LLM
embeddings -> transformer -> model output

- Data pipeline
Tokenization -> Batching -> Dataset Structure

Tokenizer: Convert raw text into model ready traing examples

Input-target pairs: Build input-target pairs from the tokenized data

Batching: Use fixed-size batches to train the model efficiently on CPU with JAX and jit compilation.

- Training

```sh
uv run -m gtp.training

or

python -m gtp.training
```
