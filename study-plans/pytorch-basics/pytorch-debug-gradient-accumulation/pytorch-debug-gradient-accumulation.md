# When two training runs should agree

Suppose four examples produce scalar gradients of 2, 4, 6 and 8 at the same weights. Training on all four together gives a mean gradient of 5. Splitting them into two equal batches gives means of 3 and 7. The target for the update is still 5.

## Two different boundaries

A **microbatch** determines how many examples the model processes at once. An **optimizer step** determines when its parameters change. The gradients in one group must describe the same version of the model.

If you compare only the final loss, an error in the first update can be hard to distinguish from an error later in the epoch. Compare the runs immediately after one update, then after two. The first point where they differ tells you which part of the loop to inspect.

## What the loss measures

The reported loss describes the predictions the model made. Regrouping the same examples at the same weights should leave that quantity unchanged.