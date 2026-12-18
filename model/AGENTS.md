# AI Learning Lab

## Objective

Build a small GPT-style language model from scratch to understand how large language models work.

This is an educational project. Understanding the technology is more important than completing the code quickly.

## Development principles

- Develop one Python module at a time.
- Explain concepts before implementing them.
- Discuss proposed changes before modifying files.
- Document code extensively.
- Use actual numerical examples from our model.
- Make intermediate calculations available for inspection.
- Do not use pretrained models or Ollama.
- Use Python and PyTorch on Ubuntu with CPU processing.

## Current configuration

- Vocabulary: 128 ASCII characters
- Context length: 128 tokens
- Embedding dimensions: 32
- Attention heads: 2
- Dimensions per head: 16
- Transformer blocks: 2
- Random seed: 42

## Current learning position

Resume from [the December 17 session log](../SESSION-2026-12-17.md). Next discussion is question answering with the existing combined model. Preserve all four training runs.

The two-block model is complete. It has 37,568 parameters, including
12,288 in the original embeddings and first attention layer. Each block
uses post-residual LayerNorm and a feed-forward network. For a numerical
review use "keep" with the untrained checkpoint and inspect the final p.

The local server and browser inspector are implemented in main.py and
index.html. The poem is in data/if.txt. Training reached 2,000 steps,
with saved checkpoints at 0, 100, 500, 1,000 and 2,000. Preserve these.
Use README.md for startup, reproducible experiments and measurement limits.
Resource readings cover the server process. The comparison replay runs
after the measured generation and must preserve random state.

The current experiment uses "If you can keep" at temperature zero.
Inspect the first difference and compare checkpoints. The Training Lab
at /training uses training.html, main.py and a separate train.py worker.
Default fresh runs reproduce the original If— experiment and also save
at 1,500 steps. The original run lacks optimizer and random state.
New runs save both, along with corpus snapshots and settings. See README.md.
Keep verification runs separate from user experiments.

## Roadmap (steps 1 through 8 complete)

1. Build the Transformer Block.
2. Assemble the complete language model.
3. Generate text using untrained weights.
4. Save the initial model checkpoint.
5. Build a local browser-based model inspection interface.
6. Train the model using Rudyard Kipling's poem *If—*.
7. Inspect how weights and predictions change during training.
8. Continue training using additional Kipling works.
9. Experiment with model growth, knowledge retention and forgetting.

Preserve model checkpoints so we can compare different stages of learning.

## Evaluation

Training Lab uses evaluate.py after saving a completed or stopped run.
The separate /evaluation tab uses evaluation.html. Manual evaluation scores a selected checkpoint without changing weights.
Reports in evaluations/ use each current data/*.txt independently. See README.md
for context, scoring and prompt definitions. Compare whole-text accuracy and
opening streak separately. Preserve the 20261217-153433-419715 run as well.

Use run_catalog in train.py for display names. Checkpoint paths remain stable.
The Training Lab requires an explicit starting choice. Playground comparisons
can use either poem independently of the selected model.
