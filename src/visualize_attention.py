import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from preprocess import load_dataset
from model import AttentionMIL

def main():
    print("[1] Memuat dataset untuk mencari sampel uji...")
    bags, labels = load_dataset("../dataset") 
    
    # Kita cari satu sampel yang berlabel "Salah" (1) untuk divisualisasikan
    sample_idx = -1
    for i, label in enumerate(labels):
        if label == 1:  # 1 = Ada Kesalahan / Lahn
            sample_idx = i
            break
            
    if sample_idx == -1:
        print("Waduh, nggak nemu sampel kelas 'Salah' di dataset.")
        return

    sample_bag = bags[sample_idx]
    true_label = labels[sample_idx]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device yang digunakan: {device}")
    
    print("[2] Memuat arsitektur dan bobot model (attention_model.pth)...")
    model = AttentionMIL(input_dim=40, hidden_dim=64, dropout_rate=0.5).to(device)
    
    # Load bobot yang barusan lu save
    model.load_state_dict(torch.load("attention_model.pth", map_location=device))
    model.eval()  # Set ke mode evaluasi/inference
    
    print("[3] Mengekstrak bobot atensi dari model...")
    bag_tensor = torch.tensor(sample_bag, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        # Model lu ngeluarin 2 output: probabilitas kelas & bobot atensi (A)
        y_prob, attention_weights = model(bag_tensor)
        
    prob_value = y_prob.item()
    # Ratakan array attention_weights biar gampang di-plot
    attention_weights = attention_weights.cpu().numpy().flatten()
    num_instances = len(attention_weights)
    
    print("[4] Memproses gambar grafik Attention Map...")
    plt.figure(figsize=(12, 6))
    
    # Bikin X-axis berdasarkan jumlah instance 
    # (Asumsi: 1 instance = 1 detik dengan overlap 50%, jadi jarak antar instance ~0.5 detik)
    time_steps = np.arange(num_instances) * 0.5 
    
    # Bikin Bar Plot buat nunjukin seberapa besar "fokus" model di tiap segmen
    sns.barplot(x=np.round(time_steps, 1), y=attention_weights, color="#EF5350", alpha=0.8)
    
    # Tambahin garis tren (Line Plot) biar makin elegan
    plt.plot(range(num_instances), attention_weights, color="#1565C0", marker='o', linewidth=2.5, markersize=8)
    
    status_prediksi = "Ada Kesalahan" if prob_value >= 0.75 else "Fashih"
    
    plt.title(f"Attention Map Model (Deteksi Lahn)\nPrediksi: {status_prediksi} ({prob_value*100:.1f}%) | Label Asli: Ada Kesalahan", 
              fontsize=16, fontweight="bold")
    plt.xlabel("Timeline Segmen Waktu (Detik)", fontsize=14)
    plt.ylabel("Bobot Atensi (Attention Weight)", fontsize=14)
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    # Simpan hasil gambar
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "attention_map_sample.png"), dpi=300)
    print("\nSELESAI! Gambar 'attention_map_sample.png' berhasil diamankan di folder src.")
    print("Grafik yang menjulang tinggi menunjukkan di segmen mana model menemukan kesalahan tajwid.")

if __name__ == "__main__":
    main()