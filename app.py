import streamlit as st
import pathlib
import platform
import os
import requests
import fastai.vision.all as fastai
from fastai.learner import load_learner

# תיקון נתיבים ללינוקס
if platform.system() == 'Linux':
    pathlib.WindowsPath = pathlib.PosixPath

MODEL_FILENAME = "fastai_classification_model_galaxies_dan_v4.7.pkl"
MODEL_URL = f"https://huggingface.co/itamar123454/galaxy1234/resolve/main/{MODEL_FILENAME}"

st.title("Galaxy Morphological Classifier")

@st.cache_resource
def get_model():
    # הורדה
    if not os.path.exists(MODEL_FILENAME):
        response = requests.get(MODEL_URL)
        with open(MODEL_FILENAME, "wb") as f:
            f.write(response.content)
    
    # טעינה בטוחה של FastAI
    # 'cpu=True' מבטיח שהטעינה תעבוד גם בלי כרטיס מסך
    return load_learner(MODEL_FILENAME, cpu=True)

try:
    with st.spinner("טוען את המודל..."):
        learn = get_model()
    
    st.success("המודל נטען בהצלחה!")
    
    uploaded_file = st.file_uploader("בחר תמונה של גלקסיה...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        img = fastai.PILImage.create(uploaded_file)
        st.image(img, caption='הגלקסיה שהועלתה', use_column_width=True)
        
        # חיזוי
        pred, pred_idx, probs = learn.predict(img)
        st.write(f"### התוצאה: {pred}")
        st.write(f"רמת בטחון: {probs[pred_idx]:.4f}")

except Exception as e:
    st.error(f"שגיאה בהפעלת המודל: {e}")