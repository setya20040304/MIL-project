import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from preprocess import load_dataset
from model import AttentionMIL

def main():
    print("[1] Memuat dataset...")
    bags, labels = load_dataset("../dataset") 
    bags_np = np.array(bags, dtype=object)
    labels_np = np.array(labels)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device yang digunakan: {device}")
    
    # Panggil arsitektur andalan lu
    model = AttentionMIL(input_dim=40, hidden_dim=64, dropout_rate=0.5).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    
    # Hitung bobot kelas biar seimbang
    num_class_0 = np.sum(labels_np == 0)
    num_class_1 = np.sum(labels_np == 1)
    pos_weight = num_class_0 / max(num_class_1, 1) 
    
    EPOCHS = 50 # Cukup 50 epoch aja biar cepat, yang penting dapet bobot atensinya
    
    print("\n[2] Mulai melatih model (Proses ini cuma butuh waktu bentar)...")
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for i in range(len(bags_np)):
            bag_tensor = torch.tensor(bags_np[i], dtype=torch.float32).to(device)
            label_tensor = torch.tensor([[labels_np[i]]], dtype=torch.float32).to(device)
            
            optimizer.zero_grad()
            y_prob, _ = model(bag_tensor)
            
            loss = criterion(y_prob, label_tensor)
            if labels_np[i] == 1:
                loss = loss * pos_weight
                
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Rata-rata Loss: {total_loss/len(bags_np):.4f}")
            
    print("\n[3] Menyimpan 'otak' model...")
    # Ini baris paling krusial buat nyimpen bobot modelnya
    torch.save(model.state_dict(), "attention_model.pth")
    print("SELESAI! File 'attention_model.pth' berhasil diamankan di folder src.")

if __name__ == "__main__":
    main()