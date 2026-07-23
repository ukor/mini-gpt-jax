from pathlib import Path

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp

from .load_data import load_and_preprocess_data
from .model import MiniGPT
from .model_options import (
    EMBEDING_DIMENSION,
    FEED_FORWARD_DIMENSION,
    MAX_LEN,
    NUMBER_HEADS,
    NUMBER_TRANSFORMER_BLOCK,
    RINGS,
    VOCABULARY_SIZE,
)

text_dl, batches_per_epoch = load_and_preprocess_data(
    file_path=Path("TinyStories-1000.txt"),
    batch_size=32,
    maxlen=MAX_LEN,
    max_stories=10_000,
    shuffle=True,
    seed=42,
)

model = MiniGPT(
    maxlen=MAX_LEN,
    vocab_size=VOCABULARY_SIZE,
    embed_dim=EMBEDING_DIMENSION,
    num_heads=NUMBER_HEADS,
    feed_forward_dim=FEED_FORWARD_DIMENSION,
    num_transformer_blocks=NUMBER_TRANSFORMER_BLOCK,
    rngs=RINGS,
)


def loss_fn(model, batch):
    inputs, targets = batch
    logits = model(inputs)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()
    return loss, logits


num_epochs = 20
total_steps = batches_per_epoch * num_epochs
warmup_steps = max(1, total_steps // 10)  # 10% warmup
print(f"Total training steps: {total_steps:,}")
print(f"Warmup steps: {warmup_steps:,}")

lr_schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0,
    peak_value=3e-4,
    warmup_steps=warmup_steps,
    decay_steps=total_steps,
    end_value=1e-5,
)


optimizer = nnx.Optimizer(
    model, optax.adamw(learning_rate=lr_schedule, weight_decay=0.01), wrt=nnx.Param
)

metrics = nnx.MultiMetric(
    loss=nnx.metrics.Average("loss"),
)


@nnx.jit
def train_step(model, optimizer, metrics, batch):
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, batch)

    metrics.update(loss=loss, logits=logits, labels=batch[1])
    optimizer.update(model, grads)


metrics_history = {"train_loss": []}

prep_target_batch = jax.vmap(
    lambda tokens: jnp.concatenate((tokens[1:], jnp.array([0])))
)

for epoch in range(num_epochs):
    step = 0
    for batch in text_dl:
        input_batch = jnp.array(jnp.array(batch).T).astype(jnp.int32)
        target_batch = prep_target_batch(jnp.array(jnp.array(batch).T)).astype(
            jnp.int32
        )
        print(".", end="")
        train_step(model, optimizer, metrics, (input_batch, target_batch))

        if (step + 1) % 2 == 0:
            for metric, value in metrics.compute().items():
                metrics_history[f"train_{metric}"].append(value)
            metrics.reset()

            current_lr = lr_schedule(step)
            print(
                f"\nEpoch: {epoch + 1}, Step {step + 1}, Loss: {metrics_history['train_loss'][-1]:.4f}, "
                f"LR: {current_lr:.2e}"
            )
        step += 1


# save model checkpoint
checkpoint_path = Path.cwd() / "model_checkpoint.orbax"

checkpointer = ocp.PyTreeCheckpointer()

checkpointer.save(checkpoint_path, nnx.state(model), force=True)
print(f"Model saved as {checkpoint_path}")
