import os
import glob
import librosa
import numpy as np

def extract_features_from_audio(file_path, duration=1.0, overlap=0.5, sr=22050, n_mfcc=13):
    """Mengekstrak 40-dimensi fitur MFCC per instance dari satu file audio (Bag)"""
    y, current_sr = librosa.load(file_path, sr=sr)
    
    hop_length_sec = duration - overlap
    hop_length_samples = int(hop_length_sec * sr)
    frame_length_samples = int(duration * sr)
    
    instances_features = []
    start_sample = 0
    
    while start_sample + frame_length_samples <= len(y):
        y_segment = y[start_sample : start_sample + frame_length_samples]
        
        # Ekstraksi Fitur Sesuai Metodologi
        mfcc_static = librosa.feature.mfcc(y=y_segment, sr=sr, n_mfcc=n_mfcc)
        mfcc_static_mean = np.mean(mfcc_static, axis=1)
        
        delta_mfcc = librosa.feature.delta(mfcc_static)
        delta_mfcc_mean = np.mean(delta_mfcc, axis=1)
        
        delta2_mfcc = librosa.feature.delta(mfcc_static, order=2)
        delta2_mfcc_mean = np.mean(delta2_mfcc, axis=1)
        
        rmse = librosa.feature.rms(y=y_segment)
        log_energy = np.log(np.mean(rmse) + 1e-6)
        
        # Gabung jadi 40 dimensi
        feature_vector = np.concatenate([
            mfcc_static_mean, delta_mfcc_mean, delta2_mfcc_mean, [log_energy]
        ])
        
        instances_features.append(feature_vector)
        start_sample += hop_length_samples
        
    return np.array(instances_features)

def load_dataset(dataset_dir="dataset"):
    """Membaca folder benar dan salah, mengembalikan list of bags dan labels"""
    bags = []
    labels = []
    
    # Mapping kelas
    classes = {"benar": 0, "salah": 1}
    
    for cls_name, cls_label in classes.items():
        folder_path = os.path.join(dataset_dir, cls_name)
        if not os.path.exists(folder_path):
            continue
            
        wav_files = glob.glob(os.path.join(folder_path, "*.wav"))
        for wav_file in wav_files:
            print(f"Memproses: {wav_file}")
            features = extract_features_from_audio(wav_file)
            if features.shape[0] > 0: # Pastikan ada instance
                bags.append(features)
                labels.append(cls_label)
                
    return bags, labels