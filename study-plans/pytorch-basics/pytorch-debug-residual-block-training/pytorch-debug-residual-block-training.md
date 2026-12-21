# Learning through a residual branch

A residual block combines its input with a learned transformation. The shortcut carries information even if the transformation stays fixed. A classifier downstream can improve by changing how it uses that information.

## Reading a checkpoint

A falling loss tells you something about the model as a whole. It tells you very little about an individual convolution. To investigate a layer, compare its weights before and after one update, then inspect its gradient immediately after backpropagation.

A missing gradient and a gradient full of zeros are different observations. A zero gradient can arise from the particular examples or activations. A missing gradient can mean that the loss has no recorded path back to the parameter.

## Following an update

A parameter can receive a useful gradient and still remain unchanged. Gradient computation and the optimizer’s update are distinct stages. Comparing the two convolutions at each stage helps locate where their behavior diverges.