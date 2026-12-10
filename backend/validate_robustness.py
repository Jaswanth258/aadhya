import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

TRAIN_DATA_PATH = os.path.join(os.path.dirname(__file__), '../training_data.csv')

def load_data():
    df = pd.read_csv(TRAIN_DATA_PATH)
    if 'Unnamed: 133' in df.columns:
        df = df.drop('Unnamed: 133', axis=1)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    X = df.drop(columns=['prognosis'])
    y = df['prognosis']
    return X, y

def top_k_accuracy(model, X_test, y_test, k=3):
    """Calculates whether the true disease is within the top-k predicted probabilities."""
    probs = model.predict_proba(X_test)
    classes = model.classes_
    top_k_hits = 0
    
    for i, true_label in enumerate(y_test):
        sorted_indices = np.argsort(probs[i])[::-1][:k]
        predicted_classes = classes[sorted_indices]
        if true_label in predicted_classes:
            top_k_hits += 1
            
    return top_k_hits / len(y_test)

def evaluate_robustness():
    print("=" * 65)
    print("🏥 CLINICAL ML ROBUSTNESS & PERTURBATION BENCHMARK")
    print("=" * 65)
    
    X, y = load_data()
    print(f"Total Patient Records: {len(X)}")
    print(f"Symptom Features: {X.shape[1]}")
    print(f"Disease Classes: {y.nunique()}")
    print("-" * 65)

    # 1. Stratified 5-Fold Cross Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_top1, fold_top3, fold_top5 = [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)

        acc1 = accuracy_score(y_val, rf.predict(X_val))
        acc3 = top_k_accuracy(rf, X_val, y_val, k=3)
        acc5 = top_k_accuracy(rf, X_val, y_val, k=5)

        fold_top1.append(acc1)
        fold_top3.append(acc3)
        fold_top5.append(acc5)

    print(f"📊 5-Fold CV Top-1 Accuracy: {np.mean(fold_top1)*100:.2f}%")
    print(f"📊 5-Fold CV Top-3 Accuracy: {np.mean(fold_top3)*100:.2f}%")
    print(f"📊 5-Fold CV Top-5 Accuracy: {np.mean(fold_top5)*100:.2f}%")
    print("-" * 65)

    # 2. Symptom Dropout / Noise Perturbation Simulation
    # Simulates real-world rural patients who forget to report 1 or 2 symptoms
    print("🧪 SIMULATING REAL-WORLD NOISE (Symptom Dropout Stress Test):")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)

    for dropout_count in [1, 2, 3]:
        noisy_X = X.copy()
        
        # Randomly drop 1, 2, or 3 present symptoms per patient
        for idx in range(len(noisy_X)):
            present_indices = np.where(noisy_X.iloc[idx].values == 1)[0]
            if len(present_indices) > dropout_count:
                drop_target = np.random.choice(present_indices, size=dropout_count, replace=False)
                noisy_X.iloc[idx, drop_target] = 0

        noisy_acc1 = accuracy_score(y, rf.predict(noisy_X))
        noisy_acc3 = top_k_accuracy(rf, noisy_X, y, k=3)
        noisy_acc5 = top_k_accuracy(rf, noisy_X, y, k=5)

        print(f"  • Dropping {dropout_count} symptom(s) per patient -> Top-1: {noisy_acc1*100:.2f}% | Top-3: {noisy_acc3*100:.2f}% | Top-5: {noisy_acc5*100:.2f}%")

    print("=" * 65)
    print("✅ Benchmark complete. This demonstrates clinical noise degradation!")

if __name__ == '__main__':
    evaluate_robustness()

