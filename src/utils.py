import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def plot_sample_images(images, labels, class_names, n_per_class=5, save_path=None):
    unique_classes = np.unique(labels)
    fig, axes = plt.subplots(len(unique_classes), n_per_class, figsize=(15, 8))
    
    for i, cls in enumerate(unique_classes):
        cls_idx = np.where(labels == cls)[0][:n_per_class]
        for j, idx in enumerate(cls_idx):
            axes[i, j].imshow(images[idx], cmap='gray')
            axes[i, j].axis('off')
            if j == 0:
                if isinstance(cls, (int, np.integer)):
                    axes[i, j].set_ylabel(class_names[cls], fontsize=10)
                else:
                    axes[i, j].set_ylabel(cls, fontsize=10)
    
    plt.suptitle("Exemples d'images par classe")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_class_distribution(labels, class_names, save_path=None):
    unique, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(10, 6))
    plt.bar([class_names[u] for u in unique], counts)
    plt.title("Distribution des classes")
    plt.xlabel("Classe")
    plt.ylabel("Nombre d'images")
    
    for i, count in enumerate(counts):
        plt.text(i, count + 10, str(count), ha='center')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history.history['accuracy'], label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    
    axes[1].plot(history.history['loss'], label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def generate_classification_report(y_true, y_pred, class_names, save_path=None):
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    print("=" * 50)
    print("RAPPORT DE CLASSIFICATION")
    print("=" * 50)
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(classification_report(y_true, y_pred, target_names=class_names))
    
    return report
