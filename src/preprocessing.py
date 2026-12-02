import os
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

IMAGE_SIZE = (128, 128)
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

def load_image(image_path, size=IMAGE_SIZE):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, size)
    img = img.astype(np.float32) / 255.0
    return img

def load_dataset(data_dir, classes=CLASSES):
    images = []
    labels = []
    
    for split in ["Training", "Testing"]:
        split_dir = Path(data_dir) / split
        if not split_dir.exists():
            continue
        for cls in classes:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            for img_path in cls_dir.glob("*.jpg"):
                img = load_image(img_path)
                if img is not None:
                    images.append(img)
                    labels.append(cls)
            for img_path in cls_dir.glob("*.png"):
                img = load_image(img_path)
                if img is not None:
                    images.append(img)
                    labels.append(cls)
    
    return np.array(images), np.array(labels)

def split_dataset(images, labels, test_size=0.2, val_size=0.1, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_ratio, random_state=random_state, stratify=y_train
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def encode_labels(y_train, y_val, y_test):
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)
    return y_train_enc, y_val_enc, y_test_enc, le

def save_processed(X_train, X_val, X_test, y_train, y_val, y_test, le, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "y_test.npy", y_test)
    
    with open(output_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    
    print(f"Données sauvegardées dans {output_dir}")

def load_processed(input_dir):
    input_dir = Path(input_dir)
    X_train = np.load(input_dir / "X_train.npy")
    X_val = np.load(input_dir / "X_val.npy")
    X_test = np.load(input_dir / "X_test.npy")
    y_train = np.load(input_dir / "y_train.npy")
    y_val = np.load(input_dir / "y_val.npy")
    y_test = np.load(input_dir / "y_test.npy")
    
    with open(input_dir / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    
    return X_train, X_val, X_test, y_train, y_val, y_test, le

def main():
    data_dir = "data/raw"
    output_dir = "data/processed"
    
    print("Chargement des images...")
    images, labels = load_dataset(data_dir)
    print(f"Total images chargees: {len(images)}")
    print(f"Distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    print("\nSplit du dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(images, labels)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    print("\nEncodage des labels...")
    y_train_enc, y_val_enc, y_test_enc, le = encode_labels(y_train, y_val, y_test)
    print(f"Classes: {list(le.classes_)}")
    
    print("\nSauvegarde...")
    save_processed(X_train, X_val, X_test, y_train_enc, y_val_enc, y_test_enc, le, output_dir)
    print("Termine!")

if __name__ == "__main__":
    main()
