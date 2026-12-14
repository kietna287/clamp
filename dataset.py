"""CIFAR-10 splits: train on train[0:49000], select checkpoints on train[49000:50000]."""
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

TRAIN = range(0, 49000)
VAL = range(49000, 50000)


def train_loader(root, batch_size, seed, num_workers):
    tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
    data = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=tf)
    return DataLoader(Subset(data, list(TRAIN)), batch_size=batch_size, shuffle=True, drop_last=True,
                      num_workers=num_workers, generator=torch.Generator().manual_seed(seed))


def tensors(root, train, indices):
    """Images in [0, 1] and labels, without augmentation."""
    data = torchvision.datasets.CIFAR10(root, train=train, download=True, transform=T.ToTensor())
    return torch.stack([data[i][0] for i in indices]), torch.tensor([data[i][1] for i in indices])
