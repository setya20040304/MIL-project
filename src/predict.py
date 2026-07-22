import torch
import librosa
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from model import AttentionMIL

# Matikan warning librosa biar terminal tetap bersih
warnings.filterwarnings('ignore')

def extract_features(audio_path, sr=22050, frame_length=1.0, hop_length=0.5):
    print(f"[*] Membaca dan memproses audio: {audio_path}")
    # Load audio
    y, sr = librosa.load(audio_path, sr=sr)
    
    # Hitung jumlah sampel per frame dan hop
    samples_per_frame = int(frame_length * sr)
    samples_per_hop = int(hop_length * sr)
    
    # Segmentasi audio (Sliding Window)
    instances = []
    for start in range(0, len(y) - samples_per_frame + 1, samples_per_hop):
        segment = y[start:start + samples_per_frame]
        
        # Ekstraksi 13 MFCC
        mfcc = librosa.feature.mfcc(y=segment, sr=sr, n_mfcc=13)
        
        # Delta dan Delta-Delta
        delta_mfcc = librosa.feature.delta(mfcc)
        delta2_mfcc = librosa.feature.delta(mfcc, order=2)
        
        # Log Energy (RMS)
        rms = librosa.feature.rms(y=segment)
        log_energy = librosa.amplitude_to_db(rms, ref=np.max)
        
        # Rata-ratakan nilai per frame untuk mendapatkan 1 vektor dimensi per instance
        mfcc_mean = np.mean(mfcc, axis=1)
        delta_mean = np.mean(delta_mfcc, axis=1)
        delta2_mean = np.mean(delta2_mfcc, axis=1)
        energy_mean = np.mean(log_energy, axis=1)
        
        # Gabungkan menjadi 40 dimensi (13 + 13 + 13 + 1)
        feature_vector = np.concatenate((mfcc_mean, delta_mean, delta2_mean, energy_mean))
        instances.append(feature_vector)
        
    return np.array(instances)

def main():
    # 1. Ganti string ini dengan path file rekaman suara lu nanti
    AUDIO_TEST_PATH = "suara_tes_adjie.wav" 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Ekstraksi fitur dari audio baru
        bag_features = extract_features(AUDIO_TEST_PATH)
    except Exception as e:
        print(f"[!] Gagal memproses audio. Pastikan file '{AUDIO_TEST_PATH}' ada di folder.")
        return

    # 2. Siapkan Model dan Load "Otak" yang udah ditraining
    print("[*] Memuat model Attention-based MIL...")
    model = AttentionMIL(input_dim=40, hidden_dim=64, dropout_rate=0.5).to(device)
    model.load_state_dict(torch.load("attention_model.pth", map_location=device))
    model.eval()
    
    # 3. Proses Inferensi (Tebak Kelas)
    print("[*] Menganalisis bacaan tajwid...")
    bag_tensor = torch.tensor(bag_features, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        y_prob, attention_weights = model(bag_tensor)
        
    prob_value = y_prob.item()
    attention_weights = attention_weights.cpu().numpy().flatten()
    num_instances = len(attention_weights)
    
    status_prediksi = "Ada Kesalahan (Lahn)" if prob_value >= 0.75 else "Fashih"
    
    print("\n" + "="*40)
    print(f" HASIL KLASIFIKASI TAHSIN")
    print("="*40)
    print(f" Prediksi Akhir : {status_prediksi}")
    print(f" Skor Keyakinan : {prob_value*100:.2f}%")
    print("="*40)
    
    # 4. Gambar Attention Map
    print("[*] Membuat visualisasi Attention Map...")
    plt.figure(figsize=(12, 6))
    time_steps = np.arange(num_instances) * 0.5 
    sns.barplot(x=np.round(time_steps, 1), y=attention_weights, color="#2E7D32" if prob_value < 0.75 else "#D32F2F", alpha=0.8)
    plt.plot(range(num_instances), attention_weights, color="#1565C0", marker='o', linewidth=2.5, markersize=8)
    
    plt.title(f"Analisis Suara Baru\nHasil: {status_prediksi} (Prob: {prob_value*100:.1f}%)", fontsize=16, fontweight="bold")
    plt.xlabel("Timeline Rekaman (Detik)", fontsize=14)
    plt.ylabel("Intensitas Fokus Model", fontsize=14)
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    output_img = "hasil_prediksi_baru.png"
    plt.savefig(output_img, dpi=300)
    print(f"[*] Visualisasi disimpan sebagai '{output_img}'")
    print("SELESAI! Silakan buka gambarnya untuk melihat di detik ke berapa model sangat fokus.")

if __name__ == "__main__":
    main()