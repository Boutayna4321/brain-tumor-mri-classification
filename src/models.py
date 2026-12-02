import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def train_knn(self, X_train, y_train, n_neighbors=5):
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
        model.fit(X_train, y_train)
        self.models['KNN'] = model
        print(f"KNN (k={n_neighbors}) entraine")
        return model
    
    def train_decision_tree(self, X_train, y_train, max_depth=15):
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        self.models['DecisionTree'] = model
        print(f"Decision Tree (max_depth={max_depth}) entraine")
        return model
    
    def train_svm(self, X_train, y_train, kernel='rbf', C=1.0):
        model = SVC(kernel=kernel, C=C, random_state=42)
        model.fit(X_train, y_train)
        self.models['SVM'] = model
        print(f"SVM (kernel={kernel}, C={C}) entraine")
        return model
    
    def train_logistic_regression(self, X_train, y_train, C=1.0, max_iter=1000):
        model = LogisticRegression(C=C, max_iter=max_iter, random_state=42)
        model.fit(X_train, y_train)
        self.models['LogisticRegression'] = model
        print(f"Logistic Regression (C={C}) entraine")
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'y_pred': y_pred
        }
        
        print(f"\n{model_name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        
        return self.results[model_name]
    
    def plot_confusion_matrix(self, model_name, class_names, save_path=None):
        if model_name not in self.results:
            print(f"Model {model_name} non trouve")
            return
        
        cm = self.results[model_name]['confusion_matrix']
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Matrice de confusion - {model_name}')
        plt.ylabel('Vrai label')
        plt.xlabel('Prediction')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Matrice sauvegardee dans {save_path}")
        plt.show()
    
    def compare_models(self, save_path=None):
        if not self.results:
            print("Aucun modele evalue")
            return
        
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        model_names = list(self.results.keys())
        
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(model_names))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [self.results[m][metric] for m in model_names]
            ax.bar(x + i * width, values, width, label=metric.capitalize())
        
        ax.set_xlabel('Modeles')
        ax.set_ylabel('Score')
        ax.set_title('Comparaison des modeles')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(model_names, rotation=45)
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def save_model(self, model_name, save_path):
        if model_name not in self.models:
            print(f"Model {model_name} non trouve")
            return
        
        with open(save_path, "wb") as f:
            pickle.dump(self.models[model_name], f)
        print(f"Modele sauvegarde dans {save_path}")
    
    def save_results(self, save_path):
        with open(save_path, "wb") as f:
            pickle.dump(self.results, f)
        print(f"Resultats sauvegardes dans {save_path}")
