import cv2
import numpy as np
import joblib

# Path to model and test image
MODEL_PATH = r"C:\kailash\Bone age prediction\model.pkl"
TEST_IMAGE_PATH = r"C:\kailash\Bone age prediction\images\BoneAge_train_0001.png"  # change this to your test image

# Load trained model
print("📥 Loading model...")
model = joblib.load(MODEL_PATH)

# Load and preprocess image
print("🩻 Loading test image...")
img = cv2.imread(TEST_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("❌ OpenCV cannot read the image. Check the path or file format.")
else:
    print(f"✅ Image loaded successfully - Shape: {img.shape}")
    
    # Preprocess same way as training
    img = cv2.resize(img, (224, 224))
    img = img.flatten().reshape(1, -1)

    # Predict bone age
    prediction = model.predict(img)[0]
    print(f"✅ Predicted Bone Age: {prediction:.2f} months")

    # Show image
    cv2.imshow("Test Image", cv2.imread(TEST_IMAGE_PATH))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
