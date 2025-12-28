import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
X_test = np.load("processed/X_test.npy")
y_test = np.load("processed/y_test.npy")

# Load model
model = tf.keras.models.load_model("models/baby_cry_model.h5")

# Jika X_test 2D → expand jadi (samples, timesteps, 1, 1) untuk CNN2D
if len(X_test.shape) == 2:
    X_test = np.expand_dims(X_test, -1)  # samples, timesteps, 1
    X_test = np.expand_dims(X_test, -1)  # samples, timesteps, 1, 1
elif len(X_test.shape) == 3:
    X_test = np.expand_dims(X_test, -1)  # samples, timesteps, channels, 1


print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# Evaluasi model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {accuracy:.4f}")
print(f"Test Loss: {loss:.4f}")

# Prediksi
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Kalau y_test masih one-hot → ambil argmax
if y_test.ndim > 1:
    y_test_classes = np.argmax(y_test, axis=1)
else:
    y_test_classes = y_test

# Report
print("\nClassification Report:\n")
print(classification_report(y_test_classes, y_pred_classes))

# Confusion matrix
cm = confusion_matrix(y_test_classes, y_pred_classes)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.savefig("results/confusion_matrix.png")
plt.show()