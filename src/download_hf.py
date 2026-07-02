import os
import shutil
import pandas as pd
from huggingface_hub import snapshot_download

def main():
    print("=== SCRIPT DOWNLOAD RAW HUGGING FACE (JALUR BYPASS WINDOWS) ===")
    print("[1] Mengunduh raw dataset... (Tunggu sebentar ya)")

    repo_path = snapshot_download(
        repo_id="MuazAhmad7/Surah_Ikhlas-Labeled_Dataset",
        repo_type="dataset"
    )

    print(f"\n[2] Dataset berhasil disedot ke cache lokal!")
    print("[3] Membaca metadata dan memilah file ke folder lu...")

    base_dir = "../dataset"
    benar_dir = os.path.join(base_dir, "benar")
    salah_dir = os.path.join(base_dir, "salah")

    os.makedirs(benar_dir, exist_ok=True)
    os.makedirs(salah_dir, exist_ok=True)

    # Cari file metadata.csv bawaan Hugging Face
    metadata_path = os.path.join(repo_path, "metadata.csv")
    if not os.path.exists(metadata_path):
        print("❌ Waduh, Metadata.csv tidak ditemukan di repositori!")
        return

    # Baca label mana yang Fashih (1) dan Lahn (0)
    df = pd.read_csv(metadata_path)
    count_benar = 0
    count_salah = 0

    for index, row in df.iterrows():
        # Ambil nama file dan labelnya dari CSV
        file_name = row['file_name']
        label = row['label']

        # Jalur file asli yang baru didownload
        source_audio = os.path.join(repo_path, file_name)

        if not os.path.exists(source_audio):
            continue

        # Tentukan mau dilempar ke folder mana
        if label == 1:
            dest_audio = os.path.join(benar_dir, os.path.basename(file_name))
            count_benar += 1
        else:
            dest_audio = os.path.join(salah_dir, os.path.basename(file_name))
            count_salah += 1

        # Copy filenya!
        shutil.copy2(source_audio, dest_audio)

    print("\n✅ EKSTRAKSI SELESAI, DJIE!")
    print(f"📊 Total Data Benar : {count_benar} file")
    print(f"📊 Total Data Salah : {count_salah} file")
    print("Folder dataset lu udah terisi penuh tanpa error FFmpeg!")

if __name__ == "__main__":
    main()