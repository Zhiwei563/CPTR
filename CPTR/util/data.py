import numpy as np
import argparse
import torch
import torch.utils.data
import torchvision
import torchvision.transforms as transforms


# ===================== SimCLR: two augmented views =====================
class TwoCropsTransform:
    """
    Apply the same base transform twice to get two independently augmented views.
    Output: (x1, x2)
    """
    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        return self.base_transform(x), self.base_transform(x)
# ======================================================================


def get_data(args: argparse.Namespace):
    if args.dataset == 'CUB-200-2011':
        return get_birds(True,
                         './data/CUB-200-2011/train_cropped',
                         './data/CUB-200-2011/train_crop',
                         './data/CUB-200-2011/test_crop',
                         args=args)
    if args.dataset == 'CARS':
        return get_cars(True,
                        './data/cars/dataset/train',
                        './data/cars/dataset/train',
                        './data/cars/dataset/test',
                        args=args)
    if args.dataset == 'Cassava_resized':
        return get_birds(True,
                         './data/Cassava_resized/train_cropped',
                         './data/Cassava_resized/train',
                         './data/Cassava_resized/test',
                         args=args)
    raise Exception(f'Could not load data set "{args.dataset}"!')


def get_dataloaders(args: argparse.Namespace):
    trainset, projectset, testset, classes, shape = get_data(args)
    c, w, h = shape
    cuda = not args.disable_cuda and torch.cuda.is_available()

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=cuda
    )

    projectloader = torch.utils.data.DataLoader(
        projectset,
        batch_size=int(args.batch_size / 4),
        shuffle=False,
        pin_memory=cuda
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=cuda
    )

    print("Num classes (k) = ", len(classes), flush=True)
    return trainloader, projectloader, testloader, classes, c


# ===================== datasets =====================
def get_birds(augment: bool,
              train_dir: str,
              project_dir: str,
              test_dir: str,
              img_size=224,
              args: argparse.Namespace = None):

    shape = (3, img_size, img_size)

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    normalize = transforms.Normalize(mean=mean, std=std)

    # ---------- test / project ----------
    transform_no_augment = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize
    ])

    # ---------- ProtoTree 原始增强 ----------
    prototree_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomOrder([
            transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
            transforms.ColorJitter((0.6, 1.4), (0.6, 1.4), (0.6, 1.4), (-0.02, 0.02)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(
                degrees=10,
                shear=(-2, 2),
                translate=[0.05, 0.05]
            ),
        ]),
        transforms.ToTensor(),
        normalize,
    ])

    # ---------- SimCLR 强增强（论文级） ----------
    simclr_strong_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            img_size, scale=(0.2, 1.0)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1
        ),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    # ---------- choose train transform ----------
    use_simclr = bool(getattr(args, 'use_simclr', False)) if args is not None else False
    strong_aug = bool(getattr(args, 'simclr_strong_aug', False)) if args is not None else False

    if use_simclr:
        base = simclr_strong_transform if strong_aug else prototree_transform
        train_transform = TwoCropsTransform(base)
    else:
        train_transform = prototree_transform

    trainset = torchvision.datasets.ImageFolder(
        train_dir, transform=train_transform
    )
    projectset = torchvision.datasets.ImageFolder(
        project_dir, transform=transform_no_augment
    )
    testset = torchvision.datasets.ImageFolder(
        test_dir, transform=transform_no_augment
    )

    classes = trainset.classes
    for i in range(len(classes)):
        classes[i] = classes[i].split('.')[-1]

    return trainset, projectset, testset, classes, shape


def get_cars(augment: bool,
             train_dir: str,
             project_dir: str,
             test_dir: str,
             img_size=224,
             args: argparse.Namespace = None):

    shape = (3, img_size, img_size)

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    normalize = transforms.Normalize(mean=mean, std=std)

    transform_no_augment = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize
    ])

    prototree_transform = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])

    simclr_strong_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    use_simclr = bool(getattr(args, 'use_simclr', False)) if args is not None else False
    strong_aug = bool(getattr(args, 'simclr_strong_aug', False)) if args is not None else False

    if use_simclr:
        base = simclr_strong_transform if strong_aug else prototree_transform
        train_transform = TwoCropsTransform(base)
    else:
        train_transform = prototree_transform

    trainset = torchvision.datasets.ImageFolder(train_dir, transform=train_transform)
    projectset = torchvision.datasets.ImageFolder(project_dir, transform=transform_no_augment)
    testset = torchvision.datasets.ImageFolder(test_dir, transform=transform_no_augment)
    classes = trainset.classes

    return trainset, projectset, testset, classes, shape
