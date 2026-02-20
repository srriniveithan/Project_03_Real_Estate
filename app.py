import streamlit as st
import pandas as pd
import joblib


# -------------------------------
# Page Config
# -------------------------------

st.set_page_config(
    page_title="Real Estate Predictor",
    layout="centered"
)


# -------------------------------
# Load Model & Features
# -------------------------------

@st.cache_resource
def load_model():
    return joblib.load("rf_model.pkl")


@st.cache_data
def load_features():
    return joblib.load("model_features.pkl")


model = load_model()
features = load_features()


# -------------------------------
# Title
# -------------------------------

st.title("🏠 Real Estate Future Price Prediction")
st.write("Predict house price after 5 years using ML")


# -------------------------------
# Inputs
# -------------------------------

st.subheader("Enter Property Details")


price = st.number_input(
    "Current Price (Lakhs)",
    min_value=1.0,
    step=1.0
)

price_sqft = st.number_input(
    "Price per SqFt",
    min_value=0.01,
    step=0.01
)

area = st.number_input(
    "Area (SqFt)",
    min_value=100,
    step=50
)

bhk = st.number_input(
    "Number of BHK (1 to 5)",
    min_value=1,
    max_value=5,
    step=1
)

amenities = st.number_input(
    "Amenities Count",
    min_value=0,
    step=1
)

transport = st.slider(
    "Transport Score (0 = Poor, 1 = Excellent)",
    0.0, 1.0, 0.5, 0.1
)


# -------------------------------
# Prediction
# -------------------------------

if st.button("🔮 Predict Future Price"):

    # Create empty dataframe
    input_data = pd.DataFrame(0, columns=features, index=[0])

    # Fill values
    if "Price_in_Lakhs" in features:
        input_data["Price_in_Lakhs"] = price

    if "Price_per_SqFt" in features:
        input_data["Price_per_SqFt"] = price_sqft

    if "Area_SqFt" in features:
        input_data["Area_SqFt"] = area

    if "BHK" in features:
        input_data["BHK"] = bhk

    if "Amenities_Count" in features:
        input_data["Amenities_Count"] = amenities

    if "Transport_Score" in features:
        input_data["Transport_Score"] = transport


    # Predict
    prediction = model.predict(input_data)[0]


    # Result
    st.success(
        f"💰 Estimated Price After 5 Years: ₹ {prediction:.2f} Lakhs"
    )

    st.info("Prediction based on trained Random Forest model")
