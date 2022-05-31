import matplotlib.pyplot as plt
from torchvision.transforms import transforms
import numpy as np
from PIL import Image
# from transform_helper import invTF

import torch
from torchvision.utils import make_grid
from math import floor, sqrt
# from tensorflow import unstack

invTF = transforms.Compose([
        transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1/0.229, 1/0.224, 1/0.225]),
        # transforms.ToPILImage()
                                ])

def show_images(x, nmax=16, iTF=True):
    fig, ax = plt.subplots(nmax, 1, figsize=(4, 8))
    # for i, ax in zip(range(nmax), axs.ravel()):
        # ax.set_ylabel(str(i))
    for i in range(nmax):
    #     print('before: ', x.shape)
        # image = torch.as_tensor(invTF(x[i, :, :, :]).squeeze(0)
        if iTF == True:
            image = invTF(x[i, :, :, :]).squeeze(0)
        else:
            image = x[i, :, :, :].squeeze(0)
        # print('after: ', image.shape)
        # ax[i].imshow(((image * 255).permute(1, 2, 0)).numpy().astype(np.uint8))
        ax[i].imshow(((image).permute(1, 2, 0)))
        ax[i].set_xticks([])
        ax[i].set_yticks([])

    plt.show()

    # floor(sqrt(nmax)), floor(sqrt(nmax)),
    # images = torch.as_tensor([transforms.ToPILImage()(x_) for x_ in x])

    # print((images.shape))
    # ax.imshow(make_grid((images.detach()[:nmax]), nrow=8).permute(1, 2, 0))
    # ax.imshow(make_grid((images.detach()[:nmax]), nrow=8).permute(1, 2, 0))

def show_batch(dl, nmax=16, iTF=True):
    for images, labels in dl:
        show_images(images, nmax, iTF)
        break
