
import streamlit as st
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
import numpy as np

# ===============================
# 1. LOAD DATASET
# ===============================
FILE_PATH = "real_estate_tokenization_500rows.csv"

def load_data():
    df = pd.read_csv(FILE_PATH)
    categorical = ["City", "Locality", "Property_Type"]
    df_encoded = pd.get_dummies(df, columns=categorical, drop_first=True)
    return df, df_encoded, categorical

# Train Model
@st.cache_resource
def train_model():
    df, df_encoded, categorical = load_data()
    TARGET = "Estimated_Price_Lakhs"

    X = df_encoded.drop(TARGET, axis=1)
    y = df_encoded[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(
        n_estimators=350,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42
    )
    model.fit(X_train, y_train)
    return model, X, categorical

# Predict function
def estimate_property_value(model, X_columns, categorical, city, locality, prop_type, area, bhk, age, demand, hpi, token_value):
    new_data = pd.DataFrame({
        "City": [city],
        "Locality": [locality],
        "Property_Type": [prop_type],
        "Area_sqft": [area],
        "BHK": [bhk],
        "Age_yrs": [age],
        "Market_Demand": [demand],
        "HPI": [hpi]
    })

    new_encoded = pd.get_dummies(new_data, columns=categorical, drop_first=True)
    new_encoded = new_encoded.reindex(columns=X_columns, fill_value=0)

    predicted_price = model.predict(new_encoded)[0]
    tokens = max(int(predicted_price / token_value), 1)

    return predicted_price, tokens

# ===============================
# Streamlit UI
# ===============================
st.title("🏡 Real Estate Tokenization using XGBoost")
st.write("Predict property price and convert to digital tokens.")

model, X, categorical = train_model()

st.sidebar.header("Enter Property Details")

city = st.sidebar.text_input("City")
locality = st.sidebar.text_input("Locality")
prop_type = st.sidebar.selectbox("Property Type", ["Apartment", "Villa", "Independent"])
area = st.sidebar.number_input("Area (sqft)", min_value=200, max_value=10000, step=50)
bhk = st.sidebar.number_input("Number of BHK", min_value=1, max_value=10, step=1)
age = st.sidebar.number_input("Property Age (years)", min_value=0, max_value=100)
demand = st.sidebar.slider("Market Demand (0-100)", 0, 100)
hpi = st.sidebar.number_input("Housing Price Index (HPI)", min_value=50.0, max_value=500.0, step=1.0)
token_value = st.sidebar.number_input("Token value (1 token = X Lakhs)", min_value=0.1, step=0.1)

if st.sidebar.button("Predict Price & Tokens"):
    if city == "" or locality == "":
        st.error("Please enter both City and Locality.")
    else:
        predicted_price, tokens = estimate_property_value(
            model, X.columns, categorical, city, locality, prop_type,
            area, bhk, age, demand, hpi, token_value
        )

        st.subheader("📊 Prediction Results")
        st.success(f"Predicted Price: **{predicted_price:.2f} Lakhs**")
        st.info(f"Tokens to Mint: **{tokens} Tokens**")