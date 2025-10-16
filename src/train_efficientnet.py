# src/train_efficientnet.py
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import os, argparse

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', required=True)
parser.add_argument('--epochs_head', type=int, default=8)
parser.add_argument('--epochs_finetune', type=int, default=8)
parser.add_argument('--batch', type=int, default=32)
parser.add_argument('--model_out', default='models/best_model_efficientnetv2b0.h5')
args = parser.parse_args()

IMG_SIZE = (224,224)
AUTOTUNE = tf.data.AUTOTUNE

# ----------------------------
# Dataset Loading
# ----------------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    args.data_dir, validation_split=0.15, subset="training", seed=42,
    image_size=IMG_SIZE, batch_size=args.batch, label_mode="categorical"
)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    args.data_dir, validation_split=0.15, subset="validation", seed=42,
    image_size=IMG_SIZE, batch_size=args.batch, label_mode="categorical"
)

# ----------------------------
# Data Augmentation
# ----------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
])

train_ds = train_ds.map(lambda x,y: (data_augmentation(preprocess_input(x)), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds   = val_ds.map(lambda x,y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

n_classes = train_ds.element_spec[1].shape[-1]


# Model Definition (EfficientNetV2B0)

base = EfficientNetV2B0(weights="imagenet", include_top=False, input_shape=(224,224,3))
x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.4)(x)
out = layers.Dense(n_classes, activation="softmax")(x)
model = Model(base.input, out)

for layer in base.layers: 
    layer.trainable = False

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    ModelCheckpoint(args.model_out, save_best_only=True, monitor="val_accuracy"),
    EarlyStopping(patience=6, restore_best_weights=True),
    ReduceLROnPlateau(patience=3, factor=0.2)
]


# Training - Stage 1 (Head)

print("🚀 Training new head layers (EfficientNetV2B0)...")
model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=callbacks)

# Fine-Tuning - Stage 2

print("🔧 Fine-tuning last 50 layers of EfficientNetV2B0...")
for layer in base.layers[-50:]: 
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune, callbacks=callbacks)

# Save Final Model
model.save(args.model_out)
print("✅ Model saved at", args.model_out)


# Evaluation: Precision, Recall, F1, Confusion Matrix

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

val_images, val_labels = [], []
for x, y in val_ds.unbatch().take(-1):
    val_images.append(x.numpy())
    val_labels.append(np.argmax(y.numpy()))
val_images = np.array(val_images)
val_labels = np.array(val_labels)

preds = model.predict(val_images, batch_size=args.batch)
pred_labels = np.argmax(preds, axis=1)

print("\n📊 Classification Report (EfficientNetV2B0):\n")
print(classification_report(val_labels, pred_labels))

cm = confusion_matrix(val_labels, pred_labels)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix - EfficientNetV2B0")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig("confusion_matrix_efficientnetv2b0.png")
print("✅ Confusion Matrix saved as confusion_matrix_efficientnetv2b0.png")
