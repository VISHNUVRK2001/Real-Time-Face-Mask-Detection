import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from preprocess import preprocess_data

# Suppress excessive oneDNN/TF logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Base directory of script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Locate dataset1 folder
candidate_paths = [
    os.path.join(BASE_DIR, "dataset1"),
    os.path.join(BASE_DIR, "web", "dataset1"),
    os.path.join(os.getcwd(), "dataset1"),
    os.path.join(os.getcwd(), "web", "dataset1")
]

data_dir = next((p for p in candidate_paths if os.path.isdir(p)), None)
if not data_dir:
    raise FileNotFoundError("Could not find dataset1 folder in candidate directories.")

print(f"Loading dataset from: {data_dir}")
X_train, X_test, y_train, y_test = preprocess_data(data_dir)
print(f"Loaded {len(X_train)} training samples and {len(X_test)} validation samples.")

# Build the CNN model
model = Sequential([
    Input(shape=(224, 224, 3)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model
print("Starting model training (10 epochs)...")
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test))

# Save the trained model in both .h5 and .keras formats
h5_path = os.path.join(BASE_DIR, "mask_detection_model.h5")
keras_path = os.path.join(BASE_DIR, "mask_detection_model.keras")

model.save(h5_path)
model.save(keras_path)
print(f"Model saved successfully to:\n - {h5_path}\n - {keras_path}")
