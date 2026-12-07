# Optional Training Branches

Two extra labs that revisit the main training contracts from a different angle.
Neither is needed for the main route in [the stage README](../README.md).

## Labs

### Manual loop to PyTorch Lightning

Rewrites the hand-built training loop with Lightning hooks and callbacks, so you
can see which jobs a framework takes over and which decisions still belong to you.
[Notebook](lightning/training-a-base-model-with-lightning.ipynb)

### Tiny Transformer revision audit

Checks the data, model, training and model-selection contracts of an existing
small-model package, without changing the main lessons' files.
[Notebook](full-model-audit/tiny-transformer-for-ai-engineers.ipynb)
