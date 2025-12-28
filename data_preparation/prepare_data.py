import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

DATA_PATH = "dataset"
CATEGORIES = ["belly_pain", "burping", "cold_hot", "discomfort", "hungry", "scared", "tired"]

X = []
y = []

for idx, category in enumerate(CATEGORIES):
    folder = os.path.join(DATA_PATH, category)
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            file_path = os.path.join(folder, file)
            try:
                # Load audio
                audio, sr = librosa.load(file_path, sr=22050)
                # Ekstrak MFCC
                mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
                mfccs_scaled = np.mean(mfccs.T, axis=0)
                X.append(mfccs_scaled)
                y.append(idx)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")

# Convert array numpy
X = np.array(X)
y = np.array(y)
y = to_categorical(y, num_classes=len(CATEGORIES))

# Split data train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save file .npy
np.save("processed/X_train.npy", X_train)
np.save("processed/X_test.npy", X_test)
np.save("processed/y_train.npy", y_train)
np.save("processed/y_test.npy", y_test)

print("Data preparation done.")
