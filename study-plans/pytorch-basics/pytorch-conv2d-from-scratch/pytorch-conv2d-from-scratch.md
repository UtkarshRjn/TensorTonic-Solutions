# Conv2d from Scratch

An edge in the upper left of an image can look much like an edge in the lower right. A convolutional layer can spot the same pattern in both places because it reuses a small set of weights across the image. Each output value records how strongly one local patch matches a filter.

## What one output value represents

Consider a filter that gives positive weight to the left side of a patch and negative weight to the right. A bright left edge and dark right edge produce a positive response. Reversing the pattern changes the sign. A region of constant brightness gives zero before the bias if the filter weights sum to zero.

The orientation matters. In the operation used by PyTorch convolution layers, the top-left filter entry pairs with the top-left patch entry. This convention is called **cross-correlation**. Flipping the filter as in mathematical convolution could reverse the response of an edge detector.

## Where a filter fits

A three-column filter on an image five columns wide can start at columns 0, 1 or 2. Starting at column 3 would require a column outside the image. With no padding, only the first three positions are valid.

The same count applies independently to height. A three-by-five image with a three-by-three filter has one valid row and three valid columns. If the filter covers the entire image, the result still has two spatial axes, each of length one.

## How color channels combine

For an RGB image, one filter contains three planes of weights. At a particular position the red patch contributes one number, the green patch contributes another and the blue patch contributes a third. The filter produces one response from those contributions.

Writing $P_c$ for a patch in channel $c$ and $W_{o,c}$ for the corresponding weights of filter $o$, the response at that position is

$$
y_o = b_o + \sum_c \langle P_c, W_{o,c}\rangle
$$

The angle brackets mean a sum of matching products. The bias belongs to the output channel. If the input is entirely zero, each output map is filled with its own bias, regardless of the number of input channels.

## What changes with more filters?

A second filter sees the same input patches but has its own weights and bias. It can respond to a horizontal edge where the first filter responds to a vertical one. The two responses occupy different output channels.

For three input channels and a three-by-three kernel, each filter has 27 weights and one bias. Four filters therefore have 112 trainable numbers. A larger image creates more places to apply those numbers. The amount of learned state stays the same, and every image in a batch uses the same filters.