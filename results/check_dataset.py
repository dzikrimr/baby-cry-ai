import os
import matplotlib.pyplot as plt

# Path dataset
DATA_PATH = "dataset"
CATEGORIES = ["belly_pain", "burping", "cold_hot", "discomfort", 
              "hungry", "laugh", "silence", "tired"]

# Hitung jumlah file per kelas
counts = {}
for category in CATEGORIES:
    folder = os.path.join(DATA_PATH, category)
    if os.path.exists(folder):
        counts[category] = len([f for f in os.listdir(folder) if f.endswith(".wav")])
    else:
        counts[category] = 0

# Print hasil
print("Jumlah file per kelas:")
for cat, count in counts.items():
    print(f"{cat}: {count}")

# Plot distribusi
plt.figure(figsize=(10,5))
plt.bar(counts.keys(), counts.values(), color="skyblue")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Jumlah file")
plt.title("Distribusi Data per Kelas")
plt.tight_layout()
plt.show()
