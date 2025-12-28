import numpy as np
import tensorflow as tf

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="models/baby_cry_model.tflite")
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Print input/output details for debugging
print("Input details:", input_details)
print("Output details:", output_details)

# Load test data
X_test = np.load("processed/X_test.npy")
X_test = np.expand_dims(X_test, axis=-1).astype(np.float32)  # Shape: (samples, 40, 1)

# Test with one sample
interpreter.set_tensor(input_details[0]['index'], X_test[0:1])
interpreter.invoke()
output_data = interpreter.get_tensor(output_details[0]['index'])

# Print prediction results
print("TFLite prediction:", output_data)
print("Predicted class:", np.argmax(output_data, axis=1))

# Compare with actual label
y_test = np.load("processed/y_test.npy")
y_test_class = np.argmax(y_test[0:1], axis=1)
print("Actual class:", y_test_class)