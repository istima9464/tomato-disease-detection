import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image, UnidentifiedImageError
from pathlib import Path

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Tomato Disease Detection',page_icon='🌱',layout='centered')
st.title('🌱 Tomato Leaf Disease Detection')
st.subheader('AI-Powered Smart Agriculture')
st.caption('MIS5306 - Machine Learning Assessment 3')
if not (BASE/'tomato_model.keras').exists() or not (BASE/'classes.json').exists():
    st.error('Model not found. Run python train_model.py first.')
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(BASE/'tomato_model.keras',compile=False)

model = load_model()
classes = json.loads((BASE/'classes.json').read_text(encoding='utf-8'))
st.write('Upload a tomato leaf image to identify its possible disease category.')
uploaded = st.file_uploader('Upload tomato leaf image',type=['jpg','jpeg','png'])
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert('RGB')
    except (UnidentifiedImageError,OSError):
        st.error('Unable to open this image. Try another file.')
        st.stop()
    st.image(image,caption='Uploaded tomato leaf',width=300)
    if st.button('Detect Disease',type='primary'):
        img = tf.image.resize(np.asarray(image),[128,128])
        prediction = model.predict(tf.expand_dims(img,0),verbose=0)[0]
        index = int(np.argmax(prediction))
        confidence = float(prediction[index])
        disease = classes[index].replace('_',' ')
        if classes[index].lower() == 'healthy':
            st.success('Prediction: Healthy Leaf')
        else:
            st.warning(f'Predicted category: {disease}')
        st.metric('Model confidence',f'{confidence*100:.2f}%')
        st.progress(confidence)
        st.subheader('Top 3 classification probabilities')
        for i in np.argsort(prediction)[::-1][:3]:
            st.write(f'{classes[i]}: {prediction[i]*100:.2f}%')
        st.caption('Educational prototype. Confidence is not a confirmed agricultural diagnosis.')
st.divider()
st.caption('CNN Image Classification | TensorFlow | Streamlit')
