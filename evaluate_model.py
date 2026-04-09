import os
import cv2
import numpy as np
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model

IMG_SIZE = 224

# -------- Build model --------
base_model = EfficientNetB0(weights=None, include_top=False, input_shape=(224,224,3))

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)

x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

x = Dense(64, activation="relu")(x)
x = Dropout(0.3)(x)

output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

model.load_weights("best_morph_model.weights.h5")

print("Model loaded successfully")

# -------- Face detector --------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def crop_face(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,5)

    if len(faces) > 0:
        x,y,w,h = faces[0]
        img = img[y:y+h, x:x+w]

    return img


def preprocess_image(path):

    img = cv2.imread(path)

    if img is None:
        return None

    img = crop_face(img)

    img = cv2.resize(img,(224,224))

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = preprocess_input(img)

    return img


def predict_with_tta(img):

    img_flip = cv2.flip(img,1)
    img_rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    batch = np.array([img, img_flip, img_rot])

    preds = model.predict(batch)

    score = np.mean(preds)

    return score


threshold = 0.6

test_dir = "test_images"

real_total = 0
real_correct = 0

morph_total = 0
morph_correct = 0


# -------- Real images --------
for file in os.listdir(os.path.join(test_dir,"Real")):

    path = os.path.join(test_dir,"Real",file)

    img = preprocess_image(path)

    if img is None:
        continue

    score = predict_with_tta(img)

    real_total += 1

    if score >= threshold:
        real_correct += 1


# -------- Morph images --------
for file in os.listdir(os.path.join(test_dir,"Morph")):

    path = os.path.join(test_dir,"Morph",file)

    img = preprocess_image(path)

    if img is None:
        continue

    score = predict_with_tta(img)

    morph_total += 1

    if score < threshold:
        morph_correct += 1


# -------- Metrics --------

real_accuracy = real_correct / real_total
morph_accuracy = morph_correct / morph_total
balanced_accuracy = (real_accuracy + morph_accuracy) / 2


print("\nResults")
print("---------------------------")

print("Real Images Correct:", real_correct,"/",real_total)
print("Morph Images Correct:", morph_correct,"/",morph_total)

print("\nReal Accuracy:", round(real_accuracy*100,2),"%")
print("Morph Accuracy:", round(morph_accuracy*100,2),"%")

print("\nBalanced Accuracy:", round(balanced_accuracy*100,2),"%")