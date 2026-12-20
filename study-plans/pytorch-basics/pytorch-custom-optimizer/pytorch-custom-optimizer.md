# Custom SGD with Momentum

Two batches can give very different advice about the same parameter. One can push a weight up and the next can push it down. Other parameters may receive a small but consistent push in the same direction across many batches. **Momentum** lets the optimizer use this recent history when it decides how far to move.

## What the buffer remembers

A gradient measures the local slope of the loss. A positive gradient means a small decrease in the parameter would reduce the loss, while a negative gradient points toward an increase.

With ordinary stochastic gradient descent, the current gradient determines the direction of the update. With momentum, a parameter also has a **buffer** that retains a fraction of the previous signal. After three updates from a zero starting buffer, the contributions are

$$
v_3 = g_3 + \mu g_2 + \mu^2 g_1
$$

The most recent gradient has its full weight. The one before it has weight $\mu$, and earlier contributions fade with each update. A momentum of zero removes all influence from previous gradients.

## Why direction can outlast a gradient

Consider a single parameter with successive gradients of 2, 2 and −1. With momentum 0.5, its buffer takes the values 2, 3 and 0.5. The last gradient is negative, yet the buffer is still positive. At a learning rate of 0.1, the parameter decreases by 0.05 on that third update.

This persistence can help when one batch temporarily disagrees with a larger trend. It can also carry a parameter past a minimum after the slope changes sign. The trajectory in the visualization illustrates that tradeoff on a surface that is steeper in one direction than the other.

## Why the state belongs to a parameter

Two layers can have identical shapes while learning unrelated features. A gradient from the first layer should have no influence on the second layer’s buffer. Even within one layer, the weight matrix and bias vector have separate histories.

A parameter group lets several tensors share settings. For example, an existing feature extractor might use a smaller learning rate than a newly added classifier. A smaller rate changes the distance traveled for a given buffer. Momentum controls how much past information that buffer retains.

## A zero gradient and an absent gradient

Imagine a buffer of 4 with momentum 0.5. A measured gradient of zero still leaves a buffer of 2, so the parameter moves. If the parameter received no gradient at all, this exercise leaves its buffer at 4 and its value unchanged. The difference becomes visible the next time that parameter participates.

## Which loss belongs to a step?

A **closure** is a callable that can reevaluate the model and prepare gradients at the current parameters. Its loss describes the prediction before the update. The parameter change itself does not need a new record for differentiation. Keeping these roles separate lets the next training batch start from the updated model.