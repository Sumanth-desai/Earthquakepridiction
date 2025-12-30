import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import os

# Try to use tf_keras for better compatibility, fallback to tensorflow.keras
try:
    from tf_keras.models import load_model
except ImportError:
    from tensorflow.keras.models import load_model

# Load the pre-trained model - try multiple possible paths
import pathlib

# Get the directory where this script is located
script_dir = pathlib.Path(__file__).parent.absolute()
current_dir = pathlib.Path.cwd()

# Try multiple possible locations
MODEL_PATHS = [
    script_dir / "earthquake_magnitude_model.h5",  # Same folder as script
    current_dir / "earthquake_magnitude_model.h5",  # Current working directory
    current_dir / "Final_Project" / "earthquake_magnitude_model.h5",  # If running from parent
    pathlib.Path("earthquake_magnitude_model.h5"),  # Relative to current dir
]

model = None
model_path_found = None
last_error = None

for MODEL_PATH in MODEL_PATHS:
    if MODEL_PATH.exists():
        model_path_found = str(MODEL_PATH)
        last_error = None
        # Try multiple loading strategies
        loading_strategies = [
            {"compile": False, "safe_mode": False},  # Most permissive
            {"compile": False},  # Standard compatibility mode
            {},  # Default loading
        ]
        
        for strategy in loading_strategies:
            try:
                model = load_model(str(MODEL_PATH), **strategy)
                st.session_state["model_loaded"] = True
                break
            except Exception as e:
                last_error = e
                continue
        
        if model is not None:
            break

if model is None:
    st.session_state["model_loaded"] = False
    if last_error:
        st.session_state["last_model_error"] = str(last_error)

# Title and description
st.title("Earthquake Magnitude Prediction")
st.markdown("""
This app predicts the magnitude of an earthquake based on input features.
You can also visualize earthquake data on a map or as a time-series plot.
""")

# Show model status
if not st.session_state.get("model_loaded", False):
    if model_path_found:
        error_msg = st.session_state.get("last_model_error", "Unknown error")
        st.error(
            f"⚠️ **Model file found at:** `{model_path_found}`\n\n"
            f"**But could not be loaded.** Error: `{error_msg}`\n\n"
            f"**Prediction feature will be disabled.**"
        )
    else:
        st.warning(
            "⚠️ Model file not found. Prediction feature will be disabled.\n\n"
            "**Please ensure:** 'earthquake_magnitude_model.h5' is in the same directory as 'earthquake_app.py'\n\n"
            f"**Searched in:**\n"
            f"- {script_dir / 'earthquake_magnitude_model.h5'}\n"
            f"- {current_dir / 'earthquake_magnitude_model.h5'}\n"
            f"- {current_dir / 'Final_Project' / 'earthquake_magnitude_model.h5'}"
        )

# Sidebar inputs
st.sidebar.header("Input Features")
latitude = st.sidebar.number_input("Latitude", value=0.0, format="%.4f")
longitude = st.sidebar.number_input("Longitude", value=0.0, format="%.4f")
magType = st.sidebar.selectbox("Magnitude Type", ["mb", "ms", "ml", "mwr", "other"])
nst = st.sidebar.number_input("Number of Stations (nst)", value=10, min_value=1)
gap = st.sidebar.number_input("Gap (degrees)", value=20.0)
dmin = st.sidebar.number_input("Minimum Distance (km)", value=10.0)
rms = st.sidebar.number_input("Root Mean Square Error (rms)", value=0.5)
location = st.sidebar.text_input("Location Description", "Unknown")
magsource = st.sidebar.selectbox("Magnitude Source", ["NEIC", "USGS", "Other"])

# Prepare data for prediction
def preprocess_input(lat, lon, mag_type, nst, gap, dmin, rms, magsource):
    # Encode categorical features (simplified example, replace as needed)
    mag_type_encoded = {"mb": 0, "ms": 1, "ml": 2, "mwr": 3, "other": 4}[mag_type]
    magsource_encoded = {"NEIC": 0, "USGS": 1, "Other": 2}[magsource]
    input_array = np.array([[lat, lon, mag_type_encoded, nst, gap, dmin, rms, magsource_encoded]])
    
    padded_array = np.pad(input_array, ((0, 0), (0, 10110 - input_array.shape[-1])), mode="constant")
    reshaped_input = padded_array.reshape(1, 1, -1)
    return reshaped_input

# Prediction
if st.button("Predict Magnitude"):
    if model is None or not st.session_state.get('model_loaded', False):
        st.error("Model not loaded. Cannot make predictions.")
    else:
        input_data = preprocess_input(latitude, longitude, magType, nst, gap, dmin, rms, magsource)
        try:
            magnitude = model.predict(input_data, verbose=0)[0][0]
            st.success(f"Predicted Magnitude: {magnitude:.2f}")
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")

# Upload data for visualization
st.header("Data Visualization")
uploaded_file = st.file_uploader("Upload Earthquake Data (CSV)", type=["csv"])
if uploaded_file:
    data = pd.read_csv(uploaded_file)

    # Map Visualization
    if st.checkbox("Show Earthquake Locations on Map"):
        if "latitude" in data.columns and "longitude" in data.columns:
            fig = px.scatter_mapbox(
                data, lat="latitude", lon="longitude",
                hover_name="place", zoom=2,
                title="Earthquake Locations",
                mapbox_style="carto-positron"
            )
            st.plotly_chart(fig)

    if st.checkbox("Show Magnitude Distribution"):
        if "mag" in data.columns:
            if "mag" in data.columns:
                fig = px.histogram(data, x="mag", title="Magnitude Distribution")
                st.plotly_chart(fig)

    if st.checkbox("Show Magnitude Over Time"):
        if "time" in data.columns and "mag" in data.columns:
            fig, ax = plt.subplots()
            ax.plot(data["time"], data["mag"], label="Magnitude", marker="o", linestyle="--")
            ax.set_xlabel("Time")
            ax.set_ylabel("Magnitude")
            ax.set_title("Earthquake Magnitude Over Time")
            st.pyplot(fig)

    # Summary Statistics
    st.subheader("Summary Statistics")
    st.write(data.describe())

# Footer
st.markdown("""
Built by Shashank, Shreyas, Pavan and Sumanth Desai
""")
