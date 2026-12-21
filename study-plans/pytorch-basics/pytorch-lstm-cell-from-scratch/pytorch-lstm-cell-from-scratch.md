# LSTM Cell from Scratch

Imagine reading “The keys to the cabinet near the stairs are missing.” By the time you reach “are,” the noun that determines the verb is several words behind you. A recurrent model needs a way to keep that information while processing the words in between.

An LSTM carries two vectors from one time step to the next. The **cell state** stores information across steps. The **hidden state** exposes part of that information to the next computation. Both can change as each word arrives.

## What a gate controls

Each gate makes a separate decision for every memory coordinate. A sigmoid turns a score into a number between zero and one. A gate value of 0.8 lets through 80% of the quantity it controls.

The **forget gate** controls how much of the previous memory survives. The **input gate** controls how much new information enters. These gates are independent, so a coordinate can retain an old value and add new evidence at the same time.

The **candidate** supplies the content of that update. Its tanh activation allows either sign, so the update can reduce a stored value as well as increase it.

## Following one memory coordinate

Suppose a coordinate starts at 0.8. A forget gate of 0.75 retains 0.6. If the candidate is −0.4 and the input gate is 0.5, the new contribution is −0.2.

$$
c_t=0.75(0.8)+0.5(-0.4)=0.4
$$

The **output gate** controls how much of the transformed memory becomes visible. With an output gate of 0.25, the hidden coordinate is about 0.095. The cell still carries 0.4 into the next step.

## Why memory can last

Along the direct path through the cell state, each step multiplies the old contribution by the forget gate. After ten steps, a constant gate of 0.99 retains about 90% of the original contribution. A gate of 0.5 retains less than 0.1%. This path can carry information and gradients over many steps when the learned gates stay close to one.

## Two sources for each decision

The current input and the previous hidden state can have different widths. Each has its own weights and bias for each gate, and both produce one score per hidden coordinate. Samples share the same parameters, while each row keeps its own memory.

Grouping the gates changes how the weights are stored. For a hidden state of width 3, each gate needs 3 scores per sample, so a packed projection produces 12 scores. The two bias contributions are added before activation, which means their sum can also be stored as one bias.