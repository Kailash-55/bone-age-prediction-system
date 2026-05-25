import os
import pandas as pd
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Paths
CSV_PATH = r"C:\kailash\Bone age prediction\BoneAge_train.csv"
IMAGE_PATH = r"C:\kailash\Bone age prediction\images"

IMG_SIZE = (224, 224)  # width x height

def load_data():
    # Load CSV
    df = pd.read_csv(CSV_PATH)
    df["ID"] = df["ID"].astype(str)
    y = df["Target"].values

    # Load images
    X = load_images(df["ID"])
    print(f"✅ Loaded {len(X)} images out of {len(df)} records")

    return train_test_split(X, y, test_size=0.2, random_state=42)

def load_images(ids):
    images = []
    for case_id in ids:
        png_path = os.path.join(IMAGE_PATH, f"{case_id}.png")
        jpg_path = os.path.join(IMAGE_PATH, f"{case_id}.jpg")

        if os.path.exists(png_path):
            path = png_path
        elif os.path.exists(jpg_path):
            path = jpg_path
        else:
            print(f"❌ Image not found: {case_id}")
            continue

        # Read image in color (3 channels) and resize
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.resize(img, IMG_SIZE)
        img = img / 255.0  # normalize
        images.append(img)

    return np.array(images, dtype=np.float32)
