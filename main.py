import sys
import os
import numpy as np
import json
from datetime import datetime
import matplotlib
matplotlib.use('Agg')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_dataset, split_dataset, encode_labels, save_processed
from src.feature_extraction import extract_features_for_dataset
from src.models import ModelTrainer
from src.cnn_model import train_cnn, evaluate_cnn, plot_training_history
from src.utils import generate_classification_report, plot_class_distribution

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

def run_pipeline():
    results = {}
    results['date'] = datetime.now().strftime("%Y-%m-%d %H:%M")
    results['classes'] = CLASSES
    
    print("=" * 60)
    print("PIPELINE DE CLASSIFICATION DE TUMEURS CEREBRALES")
    print("=" * 60)
    
    print("\n[1/6] Chargement des donnees...")
    images, labels = load_dataset("data/raw")
    results['dataset_size'] = len(images)
    unique, counts = np.unique(labels, return_counts=True)
    results['class_distribution'] = dict(zip(unique.tolist(), counts.tolist()))
    print(f"Total: {len(images)} images")
    
    print("\n[2/6] Split du dataset...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(images, labels)
    y_train_enc, y_val_enc, y_test_enc, le = encode_labels(y_train, y_val, y_test)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    print("\n[3/6] Extraction de features...")
    X_train_feat, X_val_feat, X_test_feat = extract_features_for_dataset(
        X_train, X_val, X_test, use_pca=True, pca_components=0.95
    )
    results['features_shape'] = X_train_feat.shape[1]
    
    print("\n[4/6] Entrainement des modeles classiques...")
    trainer = ModelTrainer()
    
    trainer.train_knn(X_train_feat, y_train_enc, n_neighbors=5)
    trainer.train_decision_tree(X_train_feat, y_train_enc, max_depth=15)
    trainer.train_svm(X_train_feat, y_train_enc, kernel='rbf', C=1.0)
    trainer.train_logistic_regression(X_train_feat, y_train_enc, C=1.0, max_iter=1000)
    
    print("\n[5/6] Evaluation des modeles...")
    for model_name in ['KNN', 'DecisionTree', 'SVM', 'LogisticRegression']:
        trainer.evaluate_model(trainer.models[model_name], X_test_feat, y_test_enc, model_name)
        trainer.plot_confusion_matrix(model_name, CLASSES, save_path=f"reports/cm_{model_name}.png")
    
    trainer.compare_models(save_path="reports/model_comparison.png")
    
    print("\n[6/6] Entrainement CNN...")
    cnn_model, cnn_history = train_cnn(X_train, y_train_enc, X_val, y_val_enc)
    plot_training_history(cnn_history, save_path="reports/cnn_history.png")
    cnn_results = evaluate_cnn(cnn_model, X_test, y_test_enc, CLASSES)
    results['cnn_accuracy'] = float(cnn_results['accuracy'])
    
    print("\nSauvegarde des resultats...")
    results['classical_models'] = {}
    for model_name, res in trainer.results.items():
        results['classical_models'][model_name] = {
            'accuracy': float(res['accuracy']),
            'precision': float(res['precision']),
            'recall': float(res['recall']),
            'f1': float(res['f1'])
        }
    
    with open("reports/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("PIPELINE TERMINE!")
    print("=" * 60)
    print(f"Meilleur modele classique: {max(trainer.results.items(), key=lambda x: x[1]['accuracy'])[0]}")
    print(f"CNN Accuracy: {results['cnn_accuracy']:.4f}")
    print("Resultats sauvegardes dans reports/results.json")

if __name__ == "__main__":
    run_pipeline()
