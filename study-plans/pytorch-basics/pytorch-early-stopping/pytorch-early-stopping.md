# Early Stopping

A model learning house prices may first pick up patterns that hold across many homes, such as how price varies with floor area. Later it may fit unusual sales in the training set more closely. Those extra adjustments can reduce training error while making estimates for other homes worse. This is **overfitting**.

## What validation measures

The validation set contains examples held out of the parameter updates. Its loss estimates how well the current model handles examples beyond the ones it trained on. A downward trend in training loss alone cannot tell us whether those changes are helping on new data.

Training loss and validation loss also describe different moments. The training mean combines batches seen as the model changes. Validation measures one fixed version of the model at the end of the epoch. A lower validation loss than training loss early on can simply reflect improvements made during that epoch.

Evaluation mode changes the behavior of layers such as dropout, which otherwise introduce randomness. Gradient tracking determines whether computations are recorded for differentiation. These are separate controls. A model can behave as it would at prediction time and still record gradients.

## Why wait after a setback?

Validation loss often fluctuates. A single increase can come from an update that helps some examples and hurts others. Stopping at the first increase could cut off a run that would soon reach a better result.

**Patience** gives the model a limited number of epochs to improve on its best measurement. The first finite measurement establishes the record. A new record starts a fresh waiting period, so two poor epochs separated by a new low are separate setbacks.

## A recovery can still fall short

Consider these validation losses over five epochs.

$$
0.40,\quad 0.32,\quad 0.29,\quad 0.35,\quad 0.31
$$

The third epoch sets the best value of 0.29. The fourth is worse. The fifth recovers some ground, but 0.31 is still above 0.29. With patience of two, training ends at epoch five. A value of exactly 0.29 would also consume the second chance, while 0.28 would reset the wait.

The comparison uses the full measurement. Two values that look identical when rounded for display can still represent a small improvement.

## The best epoch and the last epoch

The best epoch identifies the lowest validation loss. The stopping epoch tells us how much training actually happened. In the example, the final two observations are the evidence that patience ran out. Both belong in the history.

Restoring an earlier model would require a saved copy of its parameters. This exercise keeps the model at the last completed epoch. If the epoch limit arrives first, the history ends there even when the validation loss is still falling.