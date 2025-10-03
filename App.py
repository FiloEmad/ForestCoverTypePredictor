import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier  # Model from notebook

# --- Page Configuration ---
st.set_page_config(
    page_title="Forest Cover Type Predictor",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --- Load Models and Preprocessing Objects ---
@st.cache_resource
def load_all_models(model_path, scaler_path, pca_path):
    """Loads the model, scaler, and PCA object."""
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        pca = joblib.load(pca_path)
        return model, scaler, pca
    except FileNotFoundError as e:
        st.error(f"Error loading files: {e}. Please ensure model.joblib, scaler.pkl, and pca.pkl are present.")
        return None, None, None


# Load all necessary files
model, scaler, pca = load_all_models('forest_cover_model.joblib', 'scaler.pkl', 'pca.pkl')

# --- Helper Data & Functions ---
COVER_TYPE_MAP = {
    1: 'Spruce/Fir', 2: 'Lodgepole Pine', 3: 'Ponderosa Pine',
    4: 'Cottonwood/Willow', 5: 'Aspen', 6: 'Douglas-fir', 7: 'Krummholz'
}

# --- UI Layout ---
st.title("🌲 Forest Cover Type Predictor v2")
st.markdown("""
Welcome! This app predicts the forest cover type based on cartographic variables. 
The model was trained on data from the Roosevelt National Forest in Colorado.

**To get a prediction, please adjust the sliders and select the options in the sidebar on the left.**
""")

st.sidebar.header("Input Features")


def get_user_input():
    """Gathers user input from the sidebar widgets."""
    # --- Raw Numerical Inputs ---
    st.sidebar.subheader("Topography & Location")
    elevation = st.sidebar.slider("Elevation (meters)", 1800, 4000, 2900)
    aspect = st.sidebar.slider("Aspect (degrees)", 0, 359, 150)
    slope = st.sidebar.slider("Slope (degrees)", 0, 60, 15)

    st.sidebar.subheader("Distance to Hydrology")
    horiz_hydro = st.sidebar.slider("Horizontal Distance to Water", 0, 1400, 250)
    vert_hydro = st.sidebar.slider("Vertical Distance to Water", -200, 600, 50)

    st.sidebar.subheader("Distance to Amenities")
    horiz_road = st.sidebar.slider("Horizontal Distance to Roadways", 0, 7000, 1500)
    horiz_fire = st.sidebar.slider("Horizontal Distance to Fire Points", 0, 7200, 2000)

    st.sidebar.subheader("Shade Information")
    hillshade_9am = st.sidebar.slider("Hillshade at 9am (0-255)", 0, 255, 210)
    hillshade_noon = st.sidebar.slider("Hillshade at Noon (0-255)", 0, 255, 225)
    hillshade_3pm = st.sidebar.slider("Hillshade at 3pm (0-255)", 0, 255, 140)

    # --- Categorical Inputs ---
    st.sidebar.subheader("Area & Soil Type")
    wilderness_area = st.sidebar.selectbox("Wilderness Area", options=list(range(1, 5)),
                                          format_func=lambda x: f"Area {x}")
    soil_type = st.sidebar.selectbox("Soil Type Code", options=list(range(1, 41)), format_func=lambda x: f"Type {x}")

    # --- Create a dictionary to hold all feature values ---
    raw_features = {
        'Elevation': elevation, 'Aspect': aspect, 'Slope': slope,
        'Horizontal_Distance_To_Hydrology': horiz_hydro, 'Vertical_Distance_To_Hydrology': vert_hydro,
        'Horizontal_Distance_To_Roadways': horiz_road, 'Hillshade_9am': hillshade_9am,
        'Hillshade_Noon': hillshade_noon, 'Hillshade_3pm': hillshade_3pm,
        'Horizontal_Distance_To_Fire_Points': horiz_fire, 'Wilderness': wilderness_area, 'Soil': soil_type
    }

    return pd.DataFrame([raw_features])


# Get user input
input_df = get_user_input()


# --- Feature Engineering and Processing ---
def process_features(df, scaler_obj, pca_obj):
    """Applies all feature engineering steps from the notebook."""

    # 1. Create Direct_Distance_To_Hydrology
    df['Direct_Distance_To_Hydrology'] = np.sqrt(
        df['Horizontal_Distance_To_Hydrology'] ** 2 + df['Vertical_Distance_To_Hydrology'] ** 2)

    # 2. Create Hillshade_PCA feature
    hillshade_features = df[['Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm']]
    hillshade_scaled = scaler_obj.transform(hillshade_features)
    df['Hillshade_PCA'] = pca_obj.transform(hillshade_scaled)[:, 0]

    # 3. Define final feature order for the model
    final_model_columns = [
        'Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Roadways',
        'Horizontal_Distance_To_Fire_Points','Wilderness' , 'Soil','Direct_Distance_To_Hydrology',
        'Hillshade_PCA'
    ]

    return df[final_model_columns]


# --- Main Panel for Displaying Results ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Your Selections")
    st.write("A summary of the features you selected:")

    # Show a clean summary of the *original* user inputs
    display_data = {
        "Feature": ["Elevation", "Aspect", "Slope", "Horizontal Dist. to Water", "Vertical Dist. to Water",
                    "Horizontal Dist. to Roadways", "Horizontal Dist. to Fire", "Wilderness Area", "Soil Type"],
        "Value": [
            input_df['Elevation'].iloc[0], input_df['Aspect'].iloc[0], input_df['Slope'].iloc[0],
            input_df['Horizontal_Distance_To_Hydrology'].iloc[0], input_df['Vertical_Distance_To_Hydrology'].iloc[0],
            input_df['Horizontal_Distance_To_Roadways'].iloc[0], input_df['Horizontal_Distance_To_Fire_Points'].iloc[0],
            input_df['Wilderness'].iloc[0],
            input_df['Soil'].iloc[0]
        ]
    }
    st.dataframe(pd.DataFrame(display_data), hide_index=True, use_container_width=True)

with col2:
    st.subheader("Prediction Result")
    if all([model, scaler, pca]):
        if st.button("Predict Cover Type", type="primary", use_container_width=True):
            with st.spinner("Engineering features and making prediction..."):
                # Process the user input to match the model's training data
                processed_df = process_features(input_df.copy(), scaler, pca)

                # Make prediction
                prediction = model.predict(processed_df)
                predicted_class = prediction[0]
                predicted_cover_type = COVER_TYPE_MAP.get(predicted_class, "Unknown")

                # Display result
                st.success(f"**Predicted Cover Type:** {predicted_cover_type}")
                # st.image("WhatsApp Image 2025-10-03 at 13.51.24_65a45953.jpg", caption="Local image", use_column_width=True)
        else:
            st.info("Click the 'Predict Cover Type' button to see the result.")
    else:
        st.warning("App is not ready. Model or preprocessing files could not be loaded.")