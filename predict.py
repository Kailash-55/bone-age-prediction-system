import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained CNN model
model = load_model("bone_age_model.keras")  # or "bone_age_model.h5" if you saved in h5

IMG_SIZE = (224, 224)

def predict_bone_age(image_path):
    # Read and preprocess the image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, IMG_SIZE)
    img = img / 255.0  # normalize
    img = np.expand_dims(img, axis=-1)  # add channel dimension
    img = np.expand_dims(img, axis=0)   # add batch dimension
    
    # Predict
    prediction = model.predict(img)
    return prediction[0][0]

# Example
predicted = predict_bone_age(r"C:\kailash\Bone age prediction\images\BoneAge_train_0001.png")
print(f"📢 Predicted Bone Age: {predicted:.2f} months")

