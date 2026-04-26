import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.title("Potato Leaf Disease Detection")

# Load model
model = tf.keras.models.load_model("model.h5")

# Class names (edit if needed)
class_names = ["Early Blight", "Late Blight", "Healthy"]

# Upload image
file = st.file_uploader("Upload leaf image", type=["jpg", "png", "jpeg"])

if file:
    image = Image.open(file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = image.resize((224, 224))  # change if your model uses different size
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    result = class_names[np.argmax(prediction)]

    st.write("### Prediction:", result)
