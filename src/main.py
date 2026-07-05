import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from preprocess import load_dataset
from model import AttentionMIL, MaxMIL, AverageMIL

def evaluate_model(model, X_test, y_test, device):
    model.eval()
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for i in range(len(X_test)):
            bag_tensor = torch.tensor(X_test[i], dtype=torch.float32).to(device)
            true_label = y_test[i]
            
            y_prob, _ = model(bag_tensor)
            # Threshold tetap 0.75 karena ini sweet spot kita
            pred_label = 1 if y_prob.item() >= 0.75 else 0 
            
            y_true.append(true_label)
            y_pred.append(pred_label)
            
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return acc, prec, rec, f1, y_true, y_pred

def main():
    print("PIPELINE SKRIPSI: 5-FOLD CV + HYPERPARAMETER TUNING")
    
    print("\n[1] Membaca Dataset (Murni Surah Al-Ikhlas)...")
    bags, labels = load_dataset("../dataset") 
    
    if len(bags) == 0:
        print("Data kosong! Pastikan path dataset benar.")
        return
        
    bags_np = np.array(bags, dtype=object)
    labels_np = np.array(labels)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[2] Device yang digunakan: {device}")
    
    K = 5
    kf = KFold(n_splits=K, shuffle=True, random_state=42)
    EPOCHS = 100 
    
    fold_acc, fold_prec, fold_rec, fold_f1 = [], [], [], []
    
    all_y_true = []
    all_y_pred = []
    all_folds_loss = []
    
    print(f"\n[3] Memulai {K}-Fold CV dengan AttentionMIL (Dim: 128, Dropout: 0.3, LR: 0.0003)...")
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(bags_np)):
        print(f"\n--- Mengamankan FOLD {fold + 1}/{K} ---")
        
        X_train, X_test = bags_np[train_idx], bags_np[test_idx]
        y_train, y_test = labels_np[train_idx], labels_np[test_idx]
        
        # AUTO-WEIGHTING
        num_class_0 = np.sum(y_train == 0)
        num_class_1 = np.sum(y_train == 1)
        pos_weight = num_class_0 / max(num_class_1, 1) 
        
        if fold == 0:
            print(f"Distribusi Data Latih: Fashih(0) = {num_class_0} | Salah(1) = {num_class_1}")
            print(f"Bobot Hukuman untuk Kelas 1: {pos_weight:.4f}")
        
        # TUNING 1 & 2: hidden_dim dinaikkan ke 128, dropout_rate diturunkan ke 0.3
        model = AttentionMIL(input_dim=40, hidden_dim=128, dropout_rate=0.3).to(device)
        criterion = nn.BCELoss()
        
        # TUNING 3: learning_rate diturunkan ke 0.0003
        optimizer = optim.Adam(model.parameters(), lr=0.0003)
        
        fold_epoch_loss = []
        
        model.train()
        for epoch in range(EPOCHS):
            total_loss = 0.0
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
                total_loss += loss.item()
            
            avg_epoch_loss = total_loss / len(X_train)
            fold_epoch_loss.append(avg_epoch_loss)
            
        all_folds_loss.append(fold_epoch_loss)
                
        acc, prec, rec, f1, y_true, y_pred = evaluate_model(model, X_test, y_test, device)
        print(f"Hasil Fold {fold + 1} -> Akurasi: {acc*100:.2f}% | Presisi: {prec*100:.2f}% | Recall: {rec*100:.2f}% | F1: {f1*100:.2f}%")
        
        fold_acc.append(acc)
        fold_prec.append(prec)
        fold_rec.append(rec)
        fold_f1.append(f1)
        
        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)
        
    print("\n=== HASIL AKHIR RATA-RATA (5-FOLD CV) ===")
    print(f"Rata-rata Akurasi  : {np.mean(fold_acc) * 100:.2f}%")
    print(f"Rata-rata Presisi  : {np.mean(fold_prec) * 100:.2f}%")
    print(f"Rata-rata Recall   : {np.mean(fold_rec) * 100:.2f}%")
    print(f"Rata-rata F1-Score : {np.mean(fold_f1) * 100:.2f}%")
    print("=========================================")

    print("\n[4] Memproses Visualisasi Grafik untuk Laporan Skripsi...")
    cm = confusion_matrix(all_y_true, all_y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=["Fashih (0)", "Lahn (1)"], 
                yticklabels=["Fashih (0)", "Lahn (1)"],
                annot_kws={"size": 14})
    plt.xlabel("Prediksi Model", fontsize=12)
    plt.ylabel("Label Asli", fontsize=12)
    plt.title("Confusion Matrix (Tuning 128 Dim)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("confusion_matrix_tuned.png", dpi=300)
    plt.close()
    
    avg_loss_per_epoch = np.mean(all_folds_loss, axis=0)
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, EPOCHS + 1), avg_loss_per_epoch, label="Training Loss", color="#d32f2f", linewidth=2.5)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Average Loss", fontsize=12)
    plt.title("Kurva Penurunan Training Loss\n(Tuning 128 Dim)", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("loss_curve_tuned.png", dpi=300)
    plt.close()
    
    print("SELESAI! Gambar hasil tuning berhasil disave.")

if __name__ == "__main__":
    main()