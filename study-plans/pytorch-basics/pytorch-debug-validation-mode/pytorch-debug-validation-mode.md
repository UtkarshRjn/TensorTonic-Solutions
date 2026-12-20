# Validation and model state

Two validation passes can disagree even when no parameter has changed. A model also carries **state** that affects its predictions.

## How the batch affects the output

Training-time BatchNorm measures each feature across the current batch. It also tracks running estimates for later use. During evaluation, a feature is normalized with those stored estimates. This lets a single example receive a prediction without needing a batch of peers.

Dropout adds a different source of variation. During training, the random choice of which activations to suppress can change each prediction. During evaluation, all activations pass through.

## What gradient tracking controls

Autograd decides whether to record operations for a later backward pass. A layer’s operating mode determines how it computes its output. You can observe the difference by checking predictions and the normalization buffers before and after validation.