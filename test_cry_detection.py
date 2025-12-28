import numpy as np
import librosa
import sounddevice as sd
from tensorflow.keras.models import load_model

# Parameter
SAMPLE_RATE = 22050  # Sama dengan prepare_data.py
DURATION = 5  # Detik per klip audio
CATEGORIES = ["belly_pain", "burping", "cold_hot", "discomfort", "hungry",
              "laugh", "noise", "silence", "tired", "scared", "lonely"]
MODEL_PATH = "models/baby_cry_model.h5"

# Load model
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

def capture_audio():
    """Rekam audio dari mikrofon."""
    print("Merekam audio ({} detik)...".format(DURATION))
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()  # Tunggu sampai rekaman selesai
    return audio.flatten()

def extract_mfcc(audio):
    """Ekstrak fitur MFCC dari audio."""
    try:
        mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return np.expand_dims(mfccs_scaled, axis=(0, 2))  # Sesuaikan dimensi untuk model
    except Exception as e:
        print(f"Error extracting MFCC: {e}")
        return None

def predict_cry(audio):
    """Prediksi kategori tangisan dengan model."""
    mfcc = extract_mfcc(audio)
    if mfcc is None:
        return "Error: Gagal mengekstrak MFCC", 0.0
    try:
        prediction = model.predict(mfcc, verbose=0)
        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = prediction[0][predicted_class]
        return CATEGORIES[predicted_class], confidence
    except Exception as e:
        print(f"Error predicting: {e}")
        return "Error: Gagal memprediksi", 0.0

def format_alert(label, confidence):
    """Format pesan alert berdasarkan prediksi."""
    if confidence > 0.7 and label in ["belly_pain", "discomfort", "hungry", "tired", "scared", "lonely"]:
        return f"Bayi menangis, sepertinya {label} (Confidence: {confidence:.2f})"
    elif label == "silence" or label == "noise" or label == "laugh":
        return f"Tidak ada tangisan: {label} (Confidence: {confidence:.2f})"
    else:
        return f"Deteksi: {label} (Confidence: {confidence:.2f})"

# Loop pengujian
print("Mulai pengujian cry detection. Tekan Ctrl+C untuk berhenti.")
try:
    while True:
        audio = capture_audio()
        label, confidence = predict_cry(audio)
        alert_message = format_alert(label, confidence)
        print(alert_message)
        user_input = input("Lanjutkan pengujian? (y/n): ")
        if user_input.lower() != 'y':
            break
except KeyboardInterrupt:
    print("\nPengujian dihentikan.")