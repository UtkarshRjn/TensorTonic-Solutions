# What a decoder can know

Consider the prefix “the train” and the longer sequence “the train arrived”. At the second position the decoder has seen exactly the same information in both runs. Its representation there should agree when the projected prefix inputs are identical.

## Following a single head

Each head has its own query and key vectors. For one query, a head scores the keys available to it and distributes a total probability of one among them. Appending a future position must leave both the allowed scores and their total probability unchanged.

At the first position there is only one allowed value. This gives a particularly useful check because the correct output there is independent of the query and key values.

## Why shape checks can pass

A token with four features and two heads contains two adjacent pairs. A tensor can have the expected dimensions while a pair from one token has moved into another token’s history. Compare a single-head run with a multi-head run to separate ordering problems from masking problems.