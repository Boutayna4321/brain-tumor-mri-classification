# Classification de tumeurs cérébrales à partir d'IRM (Deep Learning)

Est-ce qu'une IA peut reconnaître une tumeur cérébrale juste en regardant une IRM ?
Ce projet compare une approche classique (descripteurs + Machine Learning) à un réseau de neurones convolutif (CNN) entraîné de zéro avec PyTorch.

> ⚠️ Projet d'apprentissage : ce n'est pas un outil de diagnostic médical.

## Les 4 classes

| Classe | Description |
|---|---|
| `glioma` | Gliome : tumeur des cellules gliales |
| `meningioma` | Méningiome : tumeur des méninges |
| `pituitary` | Tumeur de l'hypophyse |
| `notumor` | Pas de tumeur |

## Résultats (jeu de test : 1 440 IRM jamais vues)

| Modèle | Accuracy |
|---|---|
| Arbre de décision | 75,6 % |
| Régression logistique | 86,3 % |
| KNN (k=5) | 90,3 % |
| SVM (RBF) | 92,1 % |
| **CNN (PyTorch)** | **96,1 %** |

Le CNN fait deux fois moins d'erreurs que le meilleur modèle classique (3,9 % contre 7,9 %).
La confusion principale reste gliome ↔ méningiome.

![Courbes d'apprentissage du CNN](reports/cnn_history.png)
![Comparaison des modèles](reports/model_comparison.png)

## Démarche

1. **Prétraitement** : niveaux de gris, redimensionnement 128×128, normalisation [0, 1], séparation stratifiée 70 / 10 / 20.
2. **Approche classique** : HOG + LBP + histogramme d'intensité, standardisation puis ACP (1 806 → 384 composantes, 95 % de variance), puis KNN, arbre de décision, SVM et régression logistique.
3. **CNN** : 4 blocs Conv (32 → 64 → 128 → 128) + ReLU + MaxPool, Dense 512 + Dropout 0,5. Adam (lr 0,001), CrossEntropy, ReduceLROnPlateau, early stopping.
4. **Évaluation** : accuracy, précision, rappel, F1-score, matrices de confusion.

Le rapport complet est dans [`reports/`](reports/Metarfi_Boutayna_Rapport_Classification_Tumeurs_Cerebrales.pdf).

## Dataset

**Brain Tumor MRI Dataset** (Masoud Nickparvar, Kaggle) :
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Le dataset n'est pas inclus dans ce dépôt. Téléchargez-le et placez-le ainsi :

```
data/raw/Training/{glioma,meningioma,notumor,pituitary}/
data/raw/Testing/{glioma,meningioma,notumor,pituitary}/
```

## Lancer le projet

```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Structure

```
├── main.py               # pipeline complet
├── src/
│   ├── preprocessing.py  # chargement, redimensionnement, split
│   ├── feature_extraction.py  # HOG, LBP, histogrammes, ACP
│   ├── models.py         # KNN, arbre, SVM, régression logistique
│   ├── cnn_model.py      # CNN PyTorch
│   └── utils.py
├── notebooks/            # exploration → évaluation
├── models/               # modèles entraînés (CNN, ACP)
└── reports/              # figures et rapport PDF
```

## Outils

Python · PyTorch · scikit-learn · OpenCV · scikit-image · NumPy · Matplotlib · Seaborn · Jupyter

## Auteure

**Boutayna Metarfi**, ENSA de Fès, Ingénierie logicielle et Intelligence Artificielle
Module Techniques d'Intelligence Artificielle (2025/2026), encadrant : Pr. Mohammed Bekkali
