
import streamlit as st
import cv2
import numpy as np

# Page configuration
st.set_page_config(
    page_title="AI Face Detection",
    page_icon="😊",
    layout="wide"
)

# Load Haar Cascade classifier
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Check classifier
if face_cascade.empty():
    st.error("Error loading Haar Cascade Classifier!")
    st.stop()

# Application title
st.title("😊 Real-Time Face Detection System")
st.write("Face Detection using Python, OpenCV and Haar Cascade Classifier")

st.divider()

# Sidebar
st.sidebar.title("Project Information")
st.sidebar.write("**Technology:** Python")
st.sidebar.write("**Library:** OpenCV")
st.sidebar.write("**Algorithm:** Haar Cascade Classifier")

st.sidebar.info("Upload an image or take a photo using your camera.")

# Input selection
option = st.radio(
    "Choose Input Method",
    ["Upload Image", "Camera"]
)

image_file = None

if option == "Upload Image":
    image_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )
else:
    image_file = st.camera_input("Take a picture")

# Face detection
if image_file is not None:

    file_bytes = np.asarray(
        bytearray(image_file.getvalue()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:
        st.error("Unable to read image.")
        st.stop()

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Draw rectangles around detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    # Convert image for Streamlit
    result = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Detection Result")
        st.image(result, use_container_width=True)

    with col2:
        st.subheader("Detection Details")
        st.metric("Total Faces Detected", len(faces))

        if len(faces) > 0:
            st.success(f"{len(faces)} face(s) detected!")
        else:
            st.warning("No faces detected.")

    st.success("Face detection completed!")

else:
    st.info("Please upload an image or take a camera photo to start detection.")

st.divider()
st.caption("Developed using Python | OpenCV | Haar Cascade Classifier")
