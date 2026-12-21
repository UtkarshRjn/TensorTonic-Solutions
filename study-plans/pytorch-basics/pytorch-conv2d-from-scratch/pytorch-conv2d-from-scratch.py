import torch
import torch.nn as nn

class Conv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size , kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (N, out_channels, H-k+1, W-k+1).
        """

        N = x.shape[0]
        H = x.shape[2]
        W = x.shape[3]
        H_out = H - self.kernel_size + 1
        W_out = W - self.kernel_size + 1

        out_images = []
        for n in range(N):
            image = x[n]       
            out_image = torch.zeros((self.out_channels, H_out, W_out))

            # conv2D (in_channel, H, W) x (out_channel, in_channel, k, k) -> (out_channel, H_out, W_out)
            for h in range(H_out):
                for w in range(W_out):
                    image_patch = image[:, h : h+self.kernel_size , w : w+self.kernel_size]

                    output_patch = image_patch * self.weight
                    output = torch.sum(output_patch, dim=(1,2,3)) # (out_channel)

                    output = output + self.bias

                    out_image[:, h, w] = output
            
            out_images.append(out_image)

        return torch.stack(out_images, dim=0)

        