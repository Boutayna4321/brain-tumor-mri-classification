import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import StandardScaler
import pickle

def extract_hog_features(images, pixels_per_cell=(16, 16), cells_per_block=(2, 2)):
    hog_features = []
    for img in images:
        feat = hog(img, pixels_per_cell=pixels_per_cell, cells_per_block=cells_per_block,
                   orientations=9, block_norm='L2-Hys', transform_sqrt=True, feature_vector=True)
        hog_features.append(feat)
    return np.array(hog_features)

def extract_lbp_features(images, radius=1, n_points=8):
    lbp_features = []
    for img in images:
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        lbp = local_binary_pattern(img_uint8, n_points, radius, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2), density=True)
        lbp_features.append(hist)
    return np.array(lbp_features)

def extract_color_histograms(images, bins=32):
    hist_features = []
    for img in images:
        hist = cv2.calcHist([img], [0], None, [bins], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-7)
        hist_features.append(hist)
    return np.array(hist_features)

def extract_all_features(images, use_hog=True, use_lbp=True, use_hist=True):
    features_list = []
    
    if use_hog:
        hog_feat = extract_hog_features(images)
        features_list.append(hog_feat)
    
    if use_lbp:
        lbp_feat = extract_lbp_features(images)
        features_list.append(lbp_feat)
    
    if use_hist:
        hist_feat = extract_color_histograms(images)
        features_list.append(hist_feat)
    
    features = np.hstack(features_list)
    return features

def apply_pca(features, n_components=0.95, save_path=None):
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components, random_state=42)
        features_pca = pca.fit_transform(features_scaled)
        print(f"PCA: {features.shape[1]} -> {features_pca.shape[1]} features ({pca.explained_variance_ratio_.sum():.2%} variance)")
    except Exception as e:
        print(f"sklearn PCA failed ({e}), using manual SVD...")
        U, S, Vt = np.linalg.svd(features_scaled, full_matrices=False)
        total_var = np.cumsum(S**2) / np.sum(S**2)
        if isinstance(n_components, float):
            n_comp = np.argmax(total_var >= n_components) + 1
        else:
            n_comp = n_components
        features_pca = U[:, :n_comp] * S[:n_comp]
        print(f"PCA (SVD): {features.shape[1]} -> {features_pca.shape[1]} features")
        pca = None
    
    if save_path:
        with open(save_path, "wb") as f:
            pickle.dump({"scaler": scaler, "pca": pca}, f)
        print(f"PCA sauvegarde dans {save_path}")
    
    return features_pca, scaler, pca

def extract_features_for_dataset(X_train, X_val, X_test, use_pca=True, pca_components=0.95):
    print("Extraction des features (train)...")
    X_train_feat = extract_all_features(X_train)
    
    print("Extraction des features (val)...")
    X_val_feat = extract_all_features(X_val)
    
    print("Extraction des features (test)...")
    X_test_feat = extract_all_features(X_test)
    
    if use_pca:
        print("\nApplication de PCA...")
        X_train_pca, scaler, pca = apply_pca(X_train_feat, n_components=pca_components, save_path="models/pca.pkl")
        X_val_pca = scaler.transform(X_val_feat)
        X_val_pca = pca.transform(X_val_pca)
        X_test_pca = scaler.transform(X_test_feat)
        X_test_pca = pca.transform(X_test_pca)
        return X_train_pca, X_val_pca, X_test_pca
    
    return X_train_feat, X_val_feat, X_test_feat
