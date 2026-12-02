import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
DATA_DIR = Path("data/raw")
IMAGE_SIZE = (128, 128)
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

def explore_dataset(data_dir):
    """Explorer la structure du dataset"""
    print("=" * 50)
    print("EXPLORATION DU DATASET")
    print("=" * 50)
    
    for split in ["Training", "Testing"]:
        split_path = data_dir / split
        if not split_path.exists():
            print(f"\nATTENTION: Dossier '{split}' non trouvé")
            continue
            
        print(f"\n--- {split} ---")
        total_images = 0
        for cls in CLASSES:
            cls_path = split_path / cls
            if cls_path.exists():
                n_images = len(list(cls_path.glob("*.jpg"))) + len(list(cls_path.glob("*.png")))
                print(f"  {cls}: {n_images} images")
                total_images += n_images
            else:
                print(f"  {cls}: DOSSIER NON TROUVÉ")
        print(f"  TOTAL: {total_images} images")

def show_sample_images(data_dir, n_per_class=3):
    """Afficher des exemples d'images par classe"""
    fig, axes = plt.subplots(len(CLASSES), n_per_class, figsize=(12, 8))
    
    for i, cls in enumerate(CLASSES):
        cls_path = data_dir / "Training" / cls
        if not cls_path.exists():
            continue
            
        images = list(cls_path.glob("*.jpg"))[:n_per_class] + list(cls_path.glob("*.png"))[:n_per_class]
        images = images[:n_per_class]
        
        for j, img_path in enumerate(images):
            img = plt.imread(img_path)
            axes[i, j].imshow(img, cmap="gray")
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_ylabel(cls, fontsize=10)
    
    plt.suptitle("Exemples d'images par classe")
    plt.tight_layout()
    plt.savefig("reports/sample_images.png", dpi=150)
    plt.show()

def main():
    print("Début de l'exploration...")
    explore_dataset(DATA_DIR)
    
    try:
        show_sample_images(DATA_DIR)
        print("\nFigure sauvegardée dans reports/sample_images.png")
    except Exception as e:
        print(f"\nErreur lors de l'affichage: {e}")
    
    print("\n" + "=" * 50)
    print("ÉTAPES SUIVANTES:")
    print("1. Télécharger le dataset depuis Kaggle")
    print("2. Extraire les images dans data/raw/")
    print("3. Relancer ce script pour vérifier")
    print("=" * 50)

if __name__ == "__main__":
    main()
