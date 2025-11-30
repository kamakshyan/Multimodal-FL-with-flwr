import os
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

root = "data/brain_tumor_dataset/1/Dataset"

modalities = {
    "CT": os.path.join(root, "Brain Tumor CT scan Images"),
    "MRI": os.path.join(root, "Brain Tumor MRI images"),
}

for modality_name, modality_path in modalities.items():
    print(f"\n=== {modality_name} ===")

    for cls in ["Healthy", "Tumor"]:
        cls_path = os.path.join(modality_path, cls)
        files = [f for f in os.listdir(cls_path) if f.endswith(".jpg")]

        print(f"{cls}: {len(files)} images")

        # Peek at 1 sample image
        sample_file = os.path.join(cls_path, files[0])
        img = Image.open(sample_file)
        print(f"  Sample file: {files[0]}")
        print(f"  Mode: {img.mode}, Size: {img.size}")

        plt.imshow(np.asarray(img), cmap="gray")
        plt.title(f"{modality_name} - {cls}")
        plt.axis("off")
        plt.show()
        plt.show()
