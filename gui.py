from pathlib import Path

import flax.nnx as nnx
import gradio as gr
import jax
from jax.sharding import SingleDeviceSharding
from orbax import checkpoint

from gtp.helper import generate_story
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

print(f"Vocab size: {VOCABULARY_SIZE}")

model = MiniGPT(
    maxlen=MAX_LEN,
    vocab_size=VOCABULARY_SIZE,
    embed_dim=EMBEDING_DIMENSION,
    num_heads=NUMBER_HEADS,
    feed_forward_dim=FEED_FORWARD_DIMENSION,
    num_transformer_blocks=NUMBER_TRANSFORMER_BLOCK,
    rngs=RINGS,
)
cpu_device = jax.devices("cpu")[0]
cpu_sharding = SingleDeviceSharding(cpu_device)

restore_args = jax.tree_util.tree_map(
    lambda _: checkpoint.ArrayRestoreArgs(sharding=cpu_sharding), nnx.state(model)
)
nnx.state(model)

checkpoint_path = Path.cwd() / "model_checkpoint.orbax"
checkpointer = checkpoint.PyTreeCheckpointer()

restored_state = checkpointer.restore(
    checkpoint_path, item=nnx.state(model), restore_args=restore_args
)

nnx.update(model, restored_state)


def create_story(story_prompt, temperature, max_new_tokens):
    return generate_story(model, story_prompt, temperature, max_new_tokens)


demo = gr.Interface(
    fn=create_story,
    inputs=[
        gr.Textbox(label="Story Prompt"),
        gr.Slider(minimum=0, maximum=1.0, value=0.8, step=0.01, label="Temperature"),
        gr.Slider(minimum=0, maximum=200, value=10, step=1, label="Max Tokens"),
    ],
    outputs=["text"],
)

demo.launch(share=True)
