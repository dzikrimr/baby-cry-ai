# convert_to_tflite.py - Tidak perlu diubah
import tensorflow as tf

# Load the Keras model
model = tf.keras.models.load_model("models/baby_cry_model.h5")

# Create the TFLite converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Tidak perlu SELECT_TF_OPS lagi karena tidak ada LSTM
# converter.target_spec.supported_ops = [
#     tf.lite.OpsSet.TFLITE_BUILTINS,
#     tf.lite.OpsSet.SELECT_TF_OPS
# ]

# Disable experimental lowering of tensor list ops
converter._experimental_lower_tensor_list_ops = False

# Convert the model to TFLite format
tflite_model = converter.convert()

# Save the TFLite model
with open("models/baby_cry_model.tflite", "wb") as f:
    f.write(tflite_model)

print("Model conversion to .tflite completed successfully!")