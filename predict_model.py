import cv2
import numpy as np
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model
import os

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

print("Model loaded for website")

# -------- Face detector --------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -------- Face crop --------
def crop_face(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    if len(faces) > 0:

        x,y,w,h = faces[0]
        print(f"[RESEARCH LOG] Face detected at (x={x}, y={y}, w={w}, h={h})")

        pad = int(0.1*w)

        x = max(0,x-pad)
        y = max(0,y-pad)

        w = min(img.shape[1]-x,w+2*pad)
        h = min(img.shape[0]-y,h+2*pad)

        img = img[y:y+h,x:x+w]
    else:
        raise ValueError("No face detected in the image. Please try again with a clear photo of a face.")
        
    return img


# -------- Preprocess --------
def preprocess_image(path):

    img = cv2.imread(path)

    if img is None:
        raise ValueError("Image not found")

    print(f"[RESEARCH LOG] Loading image from path: {path}")
    img = crop_face(img)
    print(f"[RESEARCH LOG] Face cropped successfully. Shape before resize: {img.shape}")
    original_cropped = img.copy() # Save a copy before standardizing
    
    img = cv2.resize(img,(224,224))
    print(f"[RESEARCH LOG] Image resized to strictly (224, 224)")

    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    img = preprocess_input(img)
    print("[RESEARCH LOG] Applied EfficientNetB0 specific preprocessing")

    return img, original_cropped


# -------- Test Time Augmentation --------
def predict_with_tta(img):

    img_flip = cv2.flip(img,1)

    img_rot1 = cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)

    img_rot2 = cv2.rotate(img,cv2.ROTATE_90_COUNTERCLOCKWISE)

    img_blur = cv2.GaussianBlur(img,(5,5),0)

    img_noise = img + np.random.normal(0,0.02,img.shape)

    batch = np.array([
        img,
        img_flip,
        img_rot1,
        img_rot2,
        img_blur,
        img_noise
    ])
    print(f"[RESEARCH LOG] Generated {len(batch)} Test-Time Augmentations (Original, Flip, Rot90, Rot270, Blur, Noise)")

    preds = model.predict(batch)
    print(f"[RESEARCH LOG] Individual TTA predictions: {preds.flatten()}")

    score = np.mean(preds)
    print(f"[RESEARCH LOG] Aggregated TTA Score (Mean): {score:.4f}")

    return score


# -------- Main Prediction Function --------
def predict_image(path):
    img, _ = preprocess_image(path)
    
    score = predict_with_tta(img)
    print(f"[RESEARCH LOG] Evaluated Score against thresholds: {score:.4f}")

    if score >= 0.65:
        result = "REAL FACE"
        print(f"[RESEARCH LOG] Decision: REAL FACE (Score >= 0.65)")

    elif score < 0.45:
        result = "MORPHED FACE"
        print(f"[RESEARCH LOG] Decision: MORPHED FACE (Score < 0.45)")

    else:
        result = "MORPHED FACE (Suspicious)"
        print(f"[RESEARCH LOG] Decision: MORPHED FACE (Suspicious) (0.45 <= Score < 0.65)")

    return result, float(score)