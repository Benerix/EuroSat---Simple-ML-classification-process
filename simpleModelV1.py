import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

ds_train, ds_val = tf.keras.utils.image_dataset_from_directory(
    "data/EuroSAT_RGB",
    validation_split=0.2,
    subset="both",
    seed=10,
    image_size=(64, 64),
    batch_size=32,
)

norm = tf.keras.layers.Normalization()
norm.adapt(ds_train.map(lambda x, y: x))

model = tf.keras.Sequential([
    tf.keras.Input(shape=(64, 64, 3)),
    norm,
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Conv2D(128, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

EPOCHS = 10

history = model.fit(
    ds_train,
    validation_data=ds_val,
    epochs=EPOCHS
)

model.save("models/eurosat_cnn.keras")


# Ai generated ->
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()