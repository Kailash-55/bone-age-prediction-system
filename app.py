import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("bone_age_model.h5", compile=False)

# or use "bone_age_model.keras" if you saved in keras format


st.title("🦴 Bone Age Prediction (CNN Model)")

uploaded_file = st.file_uploader("Upload an X-ray image", type=["png", "jpg", "jpeg"])
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_column_width=True)

    img = image.resize((224,224))
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # batch dim

    if st.button("Predict Bone Age"):
        prediction = model.predict(img_array)[0][0]
        st.success(f"Predicted Bone Age: {prediction:.2f} months ({prediction/12:.2f} years)")
