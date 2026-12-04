import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# ==========================================
# LOAD THE TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model("model/waste_classifier.keras")

print("Model loaded successfully!")

# ==========================================
# PREPARE VALIDATION DATA
# ==========================================

dataset_path = "dataset"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

validation_data = datagen.flow_from_directory(
    dataset_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# ==========================================
# EVALUATE MODEL
# ==========================================

loss, accuracy = model.evaluate(validation_data)

print("\n========================================")
print("MODEL EVALUATION")
print("========================================")

print(f"Validation Loss: {loss:.4f}")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# MAKE PREDICTIONS
# ==========================================

predictions = model.predict(validation_data)

predicted_classes = np.argmax(predictions, axis=1)
true_classes = validation_data.classes

class_names = list(validation_data.class_indices.keys())

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(
    classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names
    )
)

# ==========================================
# CONFUSION MATRIX
# ==========================================

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

cm = confusion_matrix(
    true_classes,
    predicted_classes
)

print(cm)