import kagglehub
import shutil
import os

src_path = kagglehub.dataset_download("murtozalikhon/brain-tumor-multimodal-image-ct-and-mri")
print("Downloaded to:", src_path)
dst_path = "data/brain_tumor_dataset" 
os.makedirs(dst_path, exist_ok=True)
shutil.move(src_path, dst_path)


print("Dataset copied/moved to:", dst_path)
