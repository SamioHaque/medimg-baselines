from pathlib import Path

import matplotlib.pyplot as plt
import medmnist
import numpy as np
from medmnist import INFO


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "outputs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    data_flag = "pneumoniamnist"
    info = INFO[data_flag]
    data_class = getattr(medmnist, info["python_class"])

    train_dataset = data_class(split="train", download=True)

    print("Dataset loaded successfully.")
    print(f"Dataset name: {info['python_class']}")
    print(f"Task: {info['task']}")
    print(f"Number of classes: {len(info['label'])}")
    print(f"Training samples: {len(train_dataset)}")

    figure_path = output_dir / "pneumonia_mnist_samples.png"

    fig, axes = plt.subplots(3, 3, figsize=(6, 6))

    for i, ax in enumerate(axes.flat):
        image, label = train_dataset[i]
        image_np = np.array(image)

        if image_np.ndim == 3 and image_np.shape[-1] == 1:
            image_np = image_np.squeeze(-1)

        ax.imshow(image_np, cmap="gray")
        ax.set_title(f"Label: {int(np.array(label).squeeze())}")
        ax.axis("off")

    fig.suptitle("PneumoniaMNIST Sample Images")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()