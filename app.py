import numpy as np
import random
from PIL import Image
from tensorflow.keras.models import load_model
import streamlit as st

model = load_model('brain_tumor_model.h5')
def predict(image_path, model):
    image = Image.open(image_path).convert('RGB')
    image = image.resize((128, 128))
    image = np.array(image)/255.0
    image = np.expand_dims(image, axis = 0)
    
    # Predictions
    unique_labels = ['glioma', 'meningioma', 'notumor', 'pituitary']
    label_maps = {idx: label for idx, label in enumerate(unique_labels)}
    pred = model.predict(image)
    pred_class = np.argmax(pred, axis = 1)[0]
    confidence = float(np.max(pred, axis = 1)[0])
    return label_maps[pred_class], round(confidence, 5)

st.title('🧠 Brain Tumor Detection 🧠')
uploaded_image = st.file_uploader(label = 'Please upload a MRI image...', type = ['jpg', 'jpeg', 'png'])
if uploaded_image is not None:
    image = Image.open(uploaded_image)
    col1, col2 = st.columns(2)
    
    with col1:
        # This is just for showing the image
        resized_img = image.resize((128,128))
        st.image(resized_img)
    
    with col2:
        button = st.button('Predict')
        if button:
            # Preprocessing and prediction
            prediction, conf = predict(uploaded_image, model)
            if 'notumor' in str(prediction).lower():
                st.success(f'Prediction: No Tumor')
            else:
                st.error(f'Prediction: {prediction.capitalize()}')
            st.info(f'Confidence: {conf * 100 :.2f}%')