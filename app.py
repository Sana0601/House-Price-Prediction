import streamlit as st
import pandas as pd
import pickle

st.title("House Price Prediction")

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

overall_qual = st.number_input(
    "Overall Quality",
    min_value=1,
    max_value=10,
    value=5
)

gr_liv_area = st.number_input(
    "Living Area (sq ft)",
    min_value=300,
    max_value=5000,
    value=1500
)

garage_cars = st.number_input(
    "Garage Cars",
    min_value=0,
    max_value=5,
    value=2
)

total_bsmt_sf = st.number_input(
    "Basement Area (sq ft)",
    min_value=0,
    max_value=3000,
    value=1000
)

full_bath = st.number_input(
    "Full Bathrooms",
    min_value=0,
    max_value=5,
    value=2
)

year_built = st.number_input(
    "Year Built",
    min_value=1800,
    max_value=2026,
    value=2000
)

if st.button("Predict House Price"):

    input_data = pd.DataFrame({
        "OverallQual": [overall_qual],
        "GrLivArea": [gr_liv_area],
        "GarageCars": [garage_cars],
        "TotalBsmtSF": [total_bsmt_sf],
        "FullBath": [full_bath],
        "YearBuilt": [year_built]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        "Predicted House Price: ₹" +
        format(prediction, ",.2f")
    )