# train_model.py - Perbaikan sederhana
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, MaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint

# Load data
X_train = np.load("processed/X_train.npy")
X_test  = np.load("processed/X_test.npy")
y_train = np.load("processed/y_train.npy")
y_test  = np.load("processed/y_test.npy")

# Ubah dimensi untuk Conv1D
X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)

# Model CNN (tanpa LSTM untuk kompatibilitas TFLite)
model = Sequential()
model.add(Conv1D(64, 3, activation='relu', input_shape=(X_train.shape[1], 1)))
model.add(BatchNormalization())
model.add(MaxPooling1D(2))
model.add(Dropout(0.3))

# Ganti LSTM dengan Flatten + Dense
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(Dense(y_train.shape[1], activation='softmax')) 

# Compile model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Callback untuk menyimpan model terbaik
checkpoint = ModelCheckpoint("models/baby_cry_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1)

# Training
history = model.fit(X_train, y_train, epochs=50, batch_size=32, 
                    validation_data=(X_test, y_test), callbacks=[checkpoint])

# Evaluasi
score = model.evaluate(X_test, y_test, verbose=0)
print("Test accuracy:", score[1])