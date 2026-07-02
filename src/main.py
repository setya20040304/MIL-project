import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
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
            pred_label = 1 if y_prob.item() >= 0.75 else 0
            
            y_true.append(true_label)
            y_pred.append(pred_label)
            
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return acc, prec, rec, f1

def main():
    print("PIPELINE SKRIPSI: 5-FOLD CV + CLASS WEIGHTING")
    
    print("\n[1] Membaca Dataset...")
    bags, labels = load_dataset("../dataset") 
    
    if len(bags) == 0:
        print("Data kosong!")
        return
        
    bags_np = np.array(bags, dtype=object)
    labels_np = np.array(labels)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[2] Device yang digunakan: {device}")
    
    K = 5
    kf = KFold(n_splits=K, shuffle=True, random_state=42)
    EPOCHS = 100 
    
    fold_acc, fold_prec, fold_rec, fold_f1 = [], [], [], []
    
    print(f"\n[3] Memulai {K}-Fold Cross Validation...")
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(bags_np)):
        print(f"\n--- Mengamankan FOLD {fold + 1}/{K} ---")
        
        X_train, X_test = bags_np[train_idx], bags_np[test_idx]
        y_train, y_test = labels_np[train_idx], labels_np[test_idx]
        
        # -------------------------------------------------------------
        # FITUR BARU: AUTO-WEIGHTING (Ngitung Proporsi Data Otomatis)
        num_class_0 = np.sum(y_train == 0)
        num_class_1 = np.sum(y_train == 1)
        
        # Kalau Kelas 1 lebih banyak, bobotnya dikecilin. Biar seimbang.
        pos_weight = num_class_0 / max(num_class_1, 1) 
        
        if fold == 0:
            print(f"Distribusi Data Latih: Fashih(0) = {num_class_0} | Salah(1) = {num_class_1}")
            print(f"Bobot Hukuman untuk Kelas 1: {pos_weight:.4f}")
        # -------------------------------------------------------------
        
        model = MaxMIL(input_dim=40, hidden_dim=64, dropout_rate=0.5).to(device)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0005)
        
        model.train()
        for epoch in range(EPOCHS):
            total_loss = 0.0
            for i in range(len(X_train)):
                bag_tensor = torch.tensor(X_train[i], dtype=torch.float32).to(device)
                label_tensor = torch.tensor([[y_train[i]]], dtype=torch.float32).to(device)
                
                optimizer.zero_grad()
                y_prob, _ = model(bag_tensor)
                
                # Hitung loss dasar
                loss = criterion(y_prob, label_tensor)
                
                # Terapkan bobot hukuman jika data aslinya adalah Kelas 1
                if y_train[i] == 1:
                    loss = loss * pos_weight
                    
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
        acc, prec, rec, f1 = evaluate_model(model, X_test, y_test, device)
        print(f"Hasil Fold {fold + 1} -> Akurasi: {acc*100:.2f}% | Presisi: {prec*100:.2f}% | Recall: {rec*100:.2f}%")
        
        fold_acc.append(acc)
        fold_prec.append(prec)
        fold_rec.append(rec)
        fold_f1.append(f1)
        
    print("\n=== HASIL AKHIR RATA-RATA (5-FOLD CV) ===")
    print(f"Rata-rata Akurasi  : {np.mean(fold_acc) * 100:.2f}%")
    print(f"Rata-rata Presisi  : {np.mean(fold_prec) * 100:.2f}%")
    print(f"Rata-rata Recall   : {np.mean(fold_rec) * 100:.2f}%")
    print(f"Rata-rata F1-Score : {np.mean(fold_f1) * 100:.2f}%")
    print("=========================================")

if __name__ == "__main__":
    main()