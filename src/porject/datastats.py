import matplotlib.pyplot as plt
import torch
import typer
from porject.data import corrupt_mnist_subset, MnistDataset


def dataset_statistics(datadir: str = "data") -> None:
    """Compute dataset statistics."""
    train_dataset, test_dataset = corrupt_mnist_subset()


    print(f"Train dataset: ")
    print(f"Number of images: {len(train_dataset)}")
    print(f"Image shape: {train_dataset[0][0].shape}")
    print("\n")
    print(f"Test dataset: ")
    print(f"Number of images: {len(test_dataset)}")
    print(f"Image shape: {test_dataset[0][0].shape}")


    train_label_distribution = torch.bincount(train_dataset.tensors[1])
    test_label_distribution = torch.bincount(test_dataset.tensors[1])

    plt.bar(range(len(train_label_distribution)), train_label_distribution)
    plt.title("Train label distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.savefig("reports/figures/train_label_distribution.png")
    plt.close()

    plt.bar( range(len(test_label_distribution)), test_label_distribution)
    plt.title("Test label distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.savefig("reports/figures/test_label_distribution.png")
    plt.close()


if __name__ == "__main__":
    typer.run(dataset_statistics)