import torch.nn as nn
from diffusers import UNet2DModel
import torch


class ClassConditionedUnet(nn.Module):
    def __init__(self, num_classes=10, class_emb_size=4, image_size=256):
        super().__init__()

        # The embedding layer will map the class label to a vector of size class_emb_size
        # self.class_emb = nn.Embedding(num_classes, class_emb_size)
        self.class_emb = nn.Embedding(num_classes+1, class_emb_size)  #!!! CFG
        self.num_classes = num_classes
        # Self.model is an unconditional UNet with extra input channels to accept the conditioning information (the class embedding)
        self.model = UNet2DModel(
                sample_size = image_size,  # the target image resolution
                in_channels = 2 + class_emb_size,  # the number of input channels, 2 because image + mask
                out_channels = 2,  # the number of output channels, , 2 because image + mask
                layers_per_block = 1,  # how many ResNet layers to use per UNet block
                block_out_channels = (32, 64, 64, 128, 128),
                # block_out_channels = (32, 64, 64),  # More channels -> more parameters
                down_block_types = (
                    "DownBlock2D",  # a regular ResNet downsampling block
                    "DownBlock2D",
                    "DownBlock2D",
                    "AttnDownBlock2D",  # a ResNet downsampling block with spatial self-attention
                    "AttnDownBlock2D",
                ),
                up_block_types = (
                    "AttnUpBlock2D",
                    "AttnUpBlock2D",  # a ResNet upsampling block with spatial self-attention
                    "UpBlock2D",
                    "UpBlock2D",  # a regular ResNet upsampling block
                    "UpBlock2D",
                ),
            )
 
    # Our forward method now takes the class labels as an additional argument
    def forward(self, x, t, class_labels):
        x = x.float()
        t = t.float()

        # Shape of x:
        bs, ch, w, h = x.shape

        # class conditioning in right shape to add as additional input channels
        class_cond = self.class_emb(class_labels)  # Map to embedding dimension
        class_cond = class_cond.view(bs, class_cond.shape[1], 1, 1).expand(bs, class_cond.shape[1], w, h)
        # x is shape (bs, 1, 28, 28) and class_cond is now (bs, 4, 28, 28)

        # Net input is now x and class cond concatenated together along dimension 1
        net_input = torch.cat((x, class_cond), 1)  # (bs, 5, 28, 28)

        # Feed this to the UNet alongside the timestep and return the prediction
        return self.model(net_input, t).sample  # (bs, 1, 28, 28)
    

