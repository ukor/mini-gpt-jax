A miniature, simplified version of Generative Pre-trained Transformer(GPT) using JAX and the `flax.nnx` library.


The model is trained from the substract of short stories from the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories).

# The Project tools
The project use [uv](https://github.com/astral-sh/uv) to manage dependencies and run the project.

I assume you have `UV` or your python environment setup, how to run the project is detailed below.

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

## Run the model

* **cli:** 

```sh
uv run main.py

or 

python main.py
```

* **GUI:**
```sh

uv run gui.py

or 

python gui.py

```

## Goal 
The goal of this project include 

- To help me build a very basic understanding of how GPT archetecture and how it come together.
- build a mental model for learning JAX
- Serve the Model and learn about hosting and scaling the model.
- Learn about storage and infrastructure.
