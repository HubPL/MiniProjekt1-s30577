from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders():
    image_size = 128
    batch_size = 32
    data_dir = "./data"

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), #standard ImageNet
        ]
    )

    train_dataset = datasets.OxfordIIITPet(
        root=data_dir,
        split="trainval",
        target_types="category",
        transform=transform,
        download=True,
    )

    test_dataset = datasets.OxfordIIITPet(
        root=data_dir,
        split="test",
        target_types="category",
        transform=transform,
        download=True,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    class_names = train_dataset.classes
    num_classes = len(class_names)

    return train_loader, test_loader, class_names, num_classes
