import matplotlib.pyplot as plt
from torchvision.transforms import transforms
from transform_helper import invTF

import torch
from torchvision.utils import make_grid
from math import floor, sqrt
# from tensorflow import unstack

def show_images(x, nmax=16):
    fig, axs = plt.subplots(4, 2, figsize=(8, 8))
    for i, ax in zip(range(nmax), axs.ravel()):
        # ax.set_ylabel(str(i))
    # for i in range(nmax):
        print('before: ', x.shape)
        image = invTF(x[i, :, :, :]).squeeze(0)
        print('after: ', image.shape)
        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])

    # floor(sqrt(nmax)), floor(sqrt(nmax)),
    # images = torch.as_tensor([transforms.ToPILImage()(x_) for x_ in x])

    # print((images.shape))
    # ax.imshow(make_grid((images.detach()[:nmax]), nrow=8).permute(1, 2, 0))
    # ax.imshow(make_grid((images.detach()[:nmax]), nrow=8).permute(1, 2, 0))

def show_batch(dl, nmax=16):
    for images, labels in dl:
        show_images(images, nmax)
        break
