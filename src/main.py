import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from preprocess import load_dataset
from model import AttentionMIL

def evaluate_model(model, X_test, y_test, device):
    model.eval()
    y_true, y_pred, y_prob_list = [], [], []
    
    with torch.no_grad():
        for i in range(len(X_test)):
            bag_tensor = torch.tensor(X_test[i], dtype=torch.float32).to(device)
            true_label = y_test[i]
            
            y_prob, _ = model(bag_tensor)
            prob_value = y_prob.item()
            
            pred_label = 1 if prob_value >= 0.75 else 0 
            
            y_true.append(true_label)
            y_pred.append(pred_label)
            y_prob_list.append(prob_value)
            
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return acc, prec, rec, f1, y_true, y_pred, y_prob_list

def main():
    print("PIPELINE SKRIPSI: MULTI-SEED EVALUATION (ROBUSTNESS TEST)")
    
    bags, labels = load_dataset("../dataset") 
    bags_np = np.array(bags, dtype=object)
    labels_np = np.array(labels)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    K = 5
    EPOCHS = 100 
    SEEDS = [1, 42, 43, 100, 123] 
    
    seed_metrics = {'acc': [], 'prec': [], 'rec': [], 'f1': [], 'auc': []}
    
    for seed in SEEDS:
        print(f"\n=========================================")
        print(f" MENGAMANKAN SEED: {seed}")
        print(f"=========================================")
        
        kf = KFold(n_splits=K, shuffle=True, random_state=seed)
        
        fold_acc, fold_prec, fold_rec, fold_f1 = [], [], [], []
        all_y_true, all_y_prob = [], []
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(bags_np)):
            X_train, X_test = bags_np[train_idx], bags_np[test_idx]
            y_train, y_test = labels_np[train_idx], labels_np[test_idx]
            
            num_class_0 = np.sum(y_train == 0)
            num_class_1 = np.sum(y_train == 1)
            pos_weight = num_class_0 / max(num_class_1, 1) 
            
            model = AttentionMIL(input_dim=40, hidden_dim=64, dropout_rate=0.5).to(device)
            criterion = nn.BCELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.0005)
            
            model.train()
            for epoch in range(EPOCHS):
                for i in range(len(X_train)):
                    bag_tensor = torch.tensor(X_train[i], dtype=torch.float32).to(device)
                    label_tensor = torch.tensor([[y_train[i]]], dtype=torch.float32).to(device)
                    
                    optimizer.zero_grad()
                    y_prob, _ = model(bag_tensor)
                    
                    loss = criterion(y_prob, label_tensor)
                    if y_train[i] == 1:
                        loss = loss * pos_weight
                        
                    loss.backward()
                    optimizer.step()
                    
            acc, prec, rec, f1, y_true, y_pred, y_prob_fold = evaluate_model(model, X_test, y_test, device)
            
            fold_acc.append(acc)
            fold_prec.append(prec)
            fold_rec.append(rec)
            fold_f1.append(f1)
            
            all_y_true.extend(y_true)
            all_y_prob.extend(y_prob_fold)
        
        avg_acc = np.mean(fold_acc)
        avg_prec = np.mean(fold_prec)
        avg_rec = np.mean(fold_rec)
        avg_f1 = np.mean(fold_f1)
        auc_score = roc_auc_score(all_y_true, all_y_prob)
        
        print(f"Rata-rata Seed {seed} -> Acc: {avg_acc*100:.2f}% | Prec: {avg_prec*100:.2f}% | Rec: {avg_rec*100:.2f}% | F1: {avg_f1*100:.2f}% | AUC: {auc_score:.4f}")
        
        seed_metrics['acc'].append(avg_acc)
        seed_metrics['prec'].append(avg_prec)
        seed_metrics['rec'].append(avg_rec)
        seed_metrics['f1'].append(avg_f1)
        seed_metrics['auc'].append(auc_score)
        
    print("\n" + "="*55)
    print(" HASIL AKHIR ROBUSTNESS TEST (5 SEEDS x 5 FOLDS)")
    print(" (Format: Mean ± Standard Deviation)")
    print("="*55)
    print(f"Accuracy  : {np.mean(seed_metrics['acc'])*100:.2f}% ± {np.std(seed_metrics['acc'])*100:.2f}%")
    print(f"Precision : {np.mean(seed_metrics['prec'])*100:.2f}% ± {np.std(seed_metrics['prec'])*100:.2f}%")
    print(f"Recall    : {np.mean(seed_metrics['rec'])*100:.2f}% ± {np.std(seed_metrics['rec'])*100:.2f}%")
    print(f"F1-Score  : {np.mean(seed_metrics['f1'])*100:.2f}% ± {np.std(seed_metrics['f1'])*100:.2f}%")
    print(f"AUC-ROC   : {np.mean(seed_metrics['auc']):.4f} ± {np.std(seed_metrics['auc']):.4f}")
    print("="*55)

    print("\n[Memproses Visualisasi Boxplot...]")
    
    # Menyiapkan data untuk Boxplot
    plot_data = {
        'Metrik': ['Akurasi']*5 + ['Presisi']*5 + ['Recall']*5 + ['F1-Score']*5 + ['AUC']*5,
        'Skor': seed_metrics['acc'] + seed_metrics['prec'] + seed_metrics['rec'] + seed_metrics['f1'] + seed_metrics['auc']
    }
    df = pd.DataFrame(plot_data)

    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Metrik', y='Skor', data=df, palette='Set2')
    # Tambahin titik-titik nilai per seed biar makin keren
    sns.stripplot(x='Metrik', y='Skor', data=df, color=".25", size=8, jitter=True)
    
    plt.title('Uji Stabilitas Model (5 Seeds x 5 Folds)', fontsize=14, fontweight='bold')
    plt.ylabel('Skor (0.0 - 1.0)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    # Contoh untuk ROC Curve
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=300)
    plt.close()
    
    print("SELESAI! Gambar 'robustness_boxplot.png' berhasil disave.")

if __name__ == "__main__":
    main()