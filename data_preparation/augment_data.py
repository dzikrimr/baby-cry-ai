import os
import numpy as np
import librosa
import soundfile as sf

# Path dataset
DATA_PATH = "dataset"
CATEGORIES = ["belly_pain", "burping", "cold_hot", "discomfort", 
              "hungry", "laugh", "silence", "tired"]

# Target minimal jumlah file per kelas (disamakan ke kelas terbanyak, misalnya ~1100)
TARGET_COUNT = 1100  

def augment_audio(audio, sr):
    augmented = []

    # Pitch shift (+2 & -2) → pakai keyword
    augmented.append(librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=2))
    augmented.append(librosa.effects.pitch_shift(y=audio, sr=sr, n_steps=-2))

    # Time stretch (lebih cepat & lebih lambat)
    augmented.append(librosa.effects.time_stretch(audio, rate=1.2))
    augmented.append(librosa.effects.time_stretch(audio, rate=0.9))

    # Tambah noise
    noise = 0.005 * np.random.randn(len(audio))
    augmented.append(audio + noise)

    return augmented

for category in CATEGORIES:
    folder = os.path.join(DATA_PATH, category)
    files = [f for f in os.listdir(folder) if f.endswith(".wav")]
    count = len(files)

    print(f"Kategori: {category}, Jumlah: {count}")

    if count < TARGET_COUNT:
        print(f"➡ Augmentasi {category} untuk menambah data...")
        idx = 0
        while len(files) < TARGET_COUNT:
            file_path = os.path.join(folder, files[idx % count])
            audio, sr = librosa.load(file_path, sr=22050)

            # Buat variasi augmentasi
            for i, aug in enumerate(augment_audio(audio, sr)):
                new_file = os.path.join(folder, f"{category}_aug_{idx}_{i}.wav")
                sf.write(new_file, aug, sr)
                files.append(new_file)

                if len(files) >= TARGET_COUNT:
                    break
            idx += 1

print("✅ Augmentasi selesai, dataset lebih seimbang!")
