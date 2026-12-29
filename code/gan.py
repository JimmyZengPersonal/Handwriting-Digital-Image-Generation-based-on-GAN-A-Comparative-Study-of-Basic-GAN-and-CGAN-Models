"""Basic GAN for handwritten digit generation on MNIST.

Final training script for the GAN experiments reported in:

    Hongzhi Zeng, "Handwriting Digital Image Generation based on GAN:
    A Comparative Study of Basic GAN and CGAN Models",
    ITM Web of Conferences 70, 03019 (2025).
    https://doi.org/10.1051/itmconf/20257003019

Architecture
------------
Generator:      100 -> 128 -> 256 -> 512 -> 1024 -> 32x32 (fully connected,
                BatchNorm + LeakyReLU; Tanh output).
Discriminator:  1024 -> 512 -> 256 -> 1 (LeakyReLU + Sigmoid), BCELoss.

Training snapshots (a 10x10 grid of generated digits and a 10x10 grid of real
test images) are written to ``results/gan/`` every ``--sample_interval``
batches, i.e. ``generated_<iter>.png`` and ``real_<iter>.png``.

Usage
-----
    python code/gan.py                     # paper settings (200 epochs)
    python code/gan.py --n_epochs 5        # quick smoke test
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.autograd import Variable
from torchvision import datasets
from torchvision.utils import save_image

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "mnist"
OUT_DIR = ROOT_DIR / "results" / "gan"

parser = argparse.ArgumentParser(description="Train a basic GAN on MNIST.")
parser.add_argument("--n_epochs", type=int, default=200, help="number of epochs of training")
parser.add_argument("--batch_size", type=int, default=64, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of second order momentum of gradient")
parser.add_argument("--latent_dim", type=int, default=100, help="dimensionality of the latent space")
parser.add_argument("--img_size", type=int, default=32, help="size of each image dimension")
parser.add_argument("--channels", type=int, default=1, help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=400, help="interval between image samples")
parser.add_argument("--out_dir", type=str, default=str(OUT_DIR), help="directory for saved samples and loss curve")
opt = parser.parse_args()
print(opt)

OUT_DIR = Path(opt.out_dir)

img_shape = (opt.channels, opt.img_size, opt.img_size)

cuda = True if torch.cuda.is_available() else False

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(opt.latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(np.prod(img_shape))),
            nn.Tanh(),
        )

    def forward(self, z):
        img = self.model(z)
        img = img.view(img.size(0), *img_shape)
        return img


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(int(np.prod(img_shape)), 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, img):
        img_flat = img.view(img.size(0), -1)
        validity = self.model(img_flat)
        return validity


# Loss function
adversarial_loss = torch.nn.BCELoss()

# Initialize generator and discriminator
generator = Generator()
discriminator = Discriminator()

if cuda:
    generator.cuda()
    discriminator.cuda()
    adversarial_loss.cuda()

# Configure data loader (MNIST is downloaded automatically on first run)
transform = transforms.Compose(
    [transforms.Resize(opt.img_size), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
)

dataloader = torch.utils.data.DataLoader(
    datasets.MNIST(str(DATA_DIR), train=True, download=True, transform=transform),
    batch_size=opt.batch_size,
    shuffle=True,
)

# Configure data loader for the test set
test_dataloader = torch.utils.data.DataLoader(
    datasets.MNIST(str(DATA_DIR), train=False, download=True, transform=transform),
    batch_size=opt.batch_size,
    shuffle=True,
)

# Optimizers
optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))

Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor


def save_images(batches_done):
    """Save a 10x10 grid of generated digits and a 10x10 grid of real test digits."""
    # Sample noise and generate images
    z = Variable(Tensor(np.random.normal(0, 1, (100, opt.latent_dim))))
    gen_imgs = generator(z)
    save_image(gen_imgs.data, str(OUT_DIR / f"generated_{batches_done}.png"), nrow=10, normalize=True)

    # Prepare real images grid from the test set without any particular order
    real_imgs = []
    for _ in range(100):  # Collect 100 images
        imgs, _ = next(iter(test_dataloader))  # Load from the test set
        real_imgs.append(imgs[0])  # Take only one image to avoid ordering

    real_imgs = torch.stack(real_imgs)
    save_image(real_imgs.data, str(OUT_DIR / f"real_{batches_done}.png"), nrow=10, normalize=True)


# ----------
#  Training
# ----------

# Initialize lists to store loss values
g_losses = []
d_losses = []

for epoch in range(opt.n_epochs):
    for i, (imgs, _) in enumerate(dataloader):

        # Adversarial ground truths
        valid = Variable(Tensor(imgs.size(0), 1).fill_(1.0), requires_grad=False)
        fake = Variable(Tensor(imgs.size(0), 1).fill_(0.0), requires_grad=False)

        # Configure input
        real_imgs = Variable(imgs.type(Tensor))

        # -----------------
        #  Train Generator
        # -----------------

        optimizer_G.zero_grad()

        # Sample noise as generator input
        z = Variable(Tensor(np.random.normal(0, 1, (imgs.shape[0], opt.latent_dim))))

        # Generate a batch of images
        gen_imgs = generator(z)

        # Loss measures generator's ability to fool the discriminator
        g_loss = adversarial_loss(discriminator(gen_imgs), valid)

        g_loss.backward()
        optimizer_G.step()

        # ---------------------
        #  Train Discriminator
        # ---------------------

        optimizer_D.zero_grad()

        # Measure discriminator's ability to classify real from generated samples
        real_loss = adversarial_loss(discriminator(real_imgs), valid)
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2

        d_loss.backward()
        optimizer_D.step()

        # Store the loss values
        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())

        print(
            "[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]"
            % (epoch, opt.n_epochs, i, len(dataloader), d_loss.item(), g_loss.item())
        )

        batches_done = epoch * len(dataloader) + i
        if batches_done % opt.sample_interval == 0:
            save_images(batches_done)

# Plot the loss curves
plt.figure(figsize=(10, 5))
plt.plot(g_losses[::1000], label="G loss")
plt.plot(d_losses[::1000], label="D loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Generator and Discriminator Loss During Training")
plt.savefig(str(OUT_DIR / "loss_curve.png"), dpi=150, bbox_inches="tight")
plt.show()
