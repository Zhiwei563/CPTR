import os
import random
from collections import defaultdict

random.seed(42)

DATASET_ROOT = "data/appleleaf9"  
OUTPUT_DIR = "splits/appleleaf9"
TRAIN_RATIO = 0.8
TEST_RATIO = 0.2

os.makedirs(OUTPUT_DIR, exist_ok=True)

class_to_images = defaultdict(list)


for cls in sorted(os.listdir(DATASET_ROOT)):
    cls_path = os.path.join(DATASET_ROOT, cls)
    if not os.path.isdir(cls_path):
        continue
    for img in os.listdir(cls_path):
        if img.lower().endswith((".jpg", ".png", ".jpeg")):
            class_to_images[cls].append(f"{cls}/{img}")

train_list, test_list = [], []


for cls, images in class_to_images.items():
    random.shuffle(images)
    n = len(images)
    n_train = int(n * TRAIN_RATIO)

    train_list.extend(images[:n_train])
    test_list.extend(images[n_train:])


def write_list(path, data):
    with open(path, "w") as f:
        for item in data:
            f.write(item + "\n")

write_list(os.path.join(OUTPUT_DIR, "train.txt"), train_list)
write_list(os.path.join(OUTPUT_DIR, "test.txt"), test_list)

print("8:2 stratified split generated successfully.")
