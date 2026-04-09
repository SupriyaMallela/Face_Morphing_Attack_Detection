import os
import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

IMG_SIZE = (224,224)
BATCH_SIZE = 8
EPOCHS = 40
DATASET_DIR = "dataset"

# -------------------------
# Face detection
# -------------------------

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_face(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    if len(faces)>0:
        x,y,w,h = faces[0]
        img = img[y:y+h,x:x+w]

    return img


# -------------------------
# Data generator
# -------------------------

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.3,
    shear_range=0.2,
    brightness_range=[0.7,1.3],
    horizontal_flip=True,
    fill_mode="nearest"
)

train_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_generator = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# -------------------------
# Model (EfficientNet)
# -------------------------

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

# Fine tuning
for layer in base_model.layers[:-50]:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)

x = Dense(256,activation="relu")(x)
x = Dropout(0.5)(x)

x = Dense(64,activation="relu")(x)
x = Dropout(0.3)(x)

output = Dense(1,activation="sigmoid")(x)

model = Model(inputs=base_model.input,outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------
# Callbacks
# -------------------------

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=4
    ),

    ModelCheckpoint(
        "best_morph_model.weights.h5",
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True
    )

]

# -------------------------
# Class weights
# -------------------------

class_weights = {
    0:2.0,  # morph
    1:1.0   # real
}

# -------------------------
# Training
# -------------------------

history = model.fit(

    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

# -------------------------
# Save final weights
# -------------------------

model.save_weights("morph_detection_weights.h5")

print("Training completed")