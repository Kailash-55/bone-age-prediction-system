import tensorflow as tf
from tensorflow.keras import layers, models
from preprocess import load_data

BATCH_SIZE = 32
EPOCHS = 10  # adjust if needed
IMG_SIZE = (224, 224, 3)

# Load dataset
X_train, X_val, y_train, y_val = load_data()

# Create TensorFlow datasets
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)) \
    .shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)) \
    .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Build simple CNN
model = models.Sequential([
    layers.Input(shape=IMG_SIZE),
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1)  # regression output
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# Train model
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

# Save model
model.save("bone_age_model.keras")
