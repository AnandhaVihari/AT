import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# MODELS
models = []
MODEL_PRESENT = False

def _try_load(path):
    try:
        if os.path.exists(path):
            return load_model(path)
    except Exception:
        return None
    return None

# Attempt to load any available models independently
_candidates = [
    './models/model2_84percentacc.h5',
    './models/82_test_acc.h5',
    './models/mobilenet_model.keras',
    './models/inceptionv3_80.h5',
]
for p in _candidates:
    m = _try_load(p)
    if m is not None:
        models.append(m)

MODEL_PRESENT = len(models) > 0

# Optional demo mode: return random labels if models are absent
DEMO_MODE = str(os.getenv('SUGARCANE_DEMO_MODE', '')).strip() == '1'

# PREDICTION

def predict_sugarcane(filepath):
    # Function to predict the health of sugarcane based on the input image
    if not MODEL_PRESENT or not models:
        if DEMO_MODE:
            # Return a random class index [0..4] for demo purposes
            return int(np.random.randint(0, 5))
        raise RuntimeError(
            "Sugarcane models not found. Please place the following files under ./models: "
            "82_test_acc.h5, mobilenet_model.keras, inceptionv3_80.h5, model2_84percentacc.h5"
        )
    # Preprocess once, then generate predictions from each model
    x = preprocess_image(filepath)
    preds = [m.predict(x) for m in models]
    preds_array = np.array(preds)  # Convert predictions list to a NumPy array
    avg_preds = np.mean(preds_array, axis=0)  # Calculate the average predictions
    # avg_preds is shape (1, num_classes); get scalar class index
    label_idx = int(np.argmax(avg_preds, axis=1)[0])
    return label_idx  # Return the predicted class index as an int

def preprocess_image(image_path, target_size=(224, 224)):
    # Function to preprocess the image before feeding it to the model
    # Load the image with the specified target size
    img = load_img(image_path, target_size=target_size)
    # Convert the image to a NumPy array
    img_array = img_to_array(img)
    # Reshape the image to match the model's input shape (add batch dimension)
    img_array = np.expand_dims(img_array, axis=0)
    # Rescale the pixel values to the range [0, 1]
    img_array /= 255.0
    return img_array  # Return the preprocessed image
