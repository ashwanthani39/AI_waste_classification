import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
# Dataset path
dataset_path = "dataset"

# Image size
IMG_SIZE = (224, 224)

# Batch size
BATCH_SIZE = 32

# Data augmentation for training images
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

# Training dataset
train_data = train_datagen.flow_from_directory(
    dataset_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)
# Validation data should NOT use augmentation
validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)
# Validation dataset
validation_data = validation_datagen.flow_from_directory(
    dataset_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

print("\nDataset preparation completed!")
print("Number of training images:", train_data.samples)
print("Number of validation images:", validation_data.samples)

print("\nClass labels:")
print(train_data.class_indices)
# ==========================================
# STEP 6: BUILD THE AI MODEL
# ==========================================

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout

# Load MobileNetV2 without its final classification layer
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze the pre-trained layers
base_model.trainable = False

# Create our waste classification model
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(6, activation="softmax")
])

# Display model structure
model.summary()
# Compile the model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel created and compiled successfully!")
# ==========================================
# STEP 7: TRAIN THE AI MODEL
# ==========================================
# ==========================================
# STEP 12: IMPROVE TRAINING
# ==========================================
# ==========================================
# STEP 13: CALCULATE CLASS WEIGHTS
# ==========================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weights = dict(
    enumerate(class_weights_array)
)
print("\nClass weights:")
print(class_weights)
EPOCHS = 15
# Stop training when validation loss stops improving
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)
print("\nStarting improved model training...")
print("=" * 50)
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS,
    callbacks=[early_stopping],
    class_weight=class_weights
)
print("\nTraining completed!")
# ==========================================
# STEP 8: SAVE THE TRAINED MODEL
# ==========================================

model.save("model/waste_classifier.keras")

print("Model saved successfully!")
# ==========================================
# STEP 11: PLOT TRAINING RESULTS
# ==========================================

import matplotlib.pyplot as plt

# Plot accuracy
plt.figure(figsize=(8, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("model/accuracy_graph.png")
plt.show()


# Plot loss
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("model/loss_graph.png")
plt.show()

print("Graphs saved successfully!")