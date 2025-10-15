import streamlit as st
from paddleocr import PaddleOCR, draw_ocr
from PIL import Image
import numpy as np
import cv2

@st.cache_resource
def load_ocr(lang='en'):
    return PaddleOCR(use_angle_cls=True, lang=lang)

st.title("PaddleOCR with Streamlit: Image Text Extraction")

lang = st.sidebar.selectbox("Select Language", ["en", "ar", "fr", "de"])

uploaded_file = st.file_uploader("Upload an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image)

    ocr = load_ocr(lang)

    with st.spinner("Extracting text..."):
        result = ocr.ocr(img_array, cls=True)

    if result and result[0]:
        st.subheader("Extracted Text")
        for idx, line in enumerate(result[0]):
            text = line[1][0]
            confidence = line[1][1]
            st.write(f"Line {idx+1}: {text} (Confidence: {confidence:.2f})")

        if st.checkbox("Draw OCR Bounding Boxes on Image"):
            boxes = [res[0] for res in result[0]]
            txts = [res[1][0] for res in result[0]]
            scores = [res[1][1] for res in result[0]]
            img_with_ocr = draw_ocr(img_array, boxes, txts, scores, font_path=None)

            result_image = Image.fromarray(cv2.cvtColor(img_with_ocr, cv2.COLOR_BGR2RGB))
            st.image(result_image, caption="Image with OCR Results", use_column_width=True)
    else:
        st.warning("No text detected.")
