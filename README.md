# 🎤 Dysarthria Detection Model (Speech Audio Classification)

## 📖 Overview
This project implements an end-to-end machine learning pipeline to classify speech audio into two clinical categories:
- **Healthy** (Control group)
- **Dysarthric** (Any severity level)

The model leverages a **hybrid feature extraction** approach combining deep semantic representations (Wav2Vec2) with traditional acoustic descriptors (MFCCs), followed by robust preprocessing and SVM classification.

## ✨ Key Features
- 🧠 **Hybrid Features**: Mean-pooled Wav2Vec2 embeddings + 40 MFCC coefficients
- 📉 **Dimensionality Reduction**: PCA retaining 96% of variance for faster, noise-resistant training
- ️ **Balanced Classification**: SVM with RBF kernel & `class_weight='balanced'`
- 📊 **Rich Evaluation**: Accuracy, classification report, and visual confusion matrix
-  **Optimized Workflow**: Auto-labeling, 3.5s audio normalization, and configurable sample limits

## ️ Architecture & Pipeline
1. **Data Scanning**: Walks through `TORGO_Data/`, auto-assigns labels based on folder names (`con` → Healthy, `dys` → Dysarthric)
2. **Feature Extraction**: Loads each `.wav`, resamples to 16kHz, extracts Wav2Vec2 + MFCCs, and concatenates into a hybrid vector
3. **Preprocessing**: Applies `RobustScaler` → `PCA(n_components=0.96)`
4. **Training**: Fits an SVM classifier with stratified 80/20 train/test split
5. **Evaluation**: Prints metrics and plots a confusion matrix

## 📦 Requirements
```bash
pip install torch librosa numpy scikit-learn transformers matplotlib seaborn
