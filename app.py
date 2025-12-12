import streamlit as st
import numpy as np
import pickle
import json
import pandas as pd

df = pd.read_csv("cleaned_data.csv")


# ------------------------------------------
# PAGE CONFIG
# ------------------------------------------
st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    page_icon="🏡",
    layout="centered"
)

# ------------------------------------------
# OPTIONAL CSS (Improves Spacing)
# ------------------------------------------
st.markdown("""
<style>
    .css-18e3th9 { padding-top: 1rem !important; }
    .css-1d391kg { padding-top: 3rem !important; }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------
# LOAD MODEL + COLUMNS
# ------------------------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("columns.json", "r") as f:
    data_cols = json.load(f)["data_columns"]

# ------------------------------------------
# HEADER UI
# ------------------------------------------
st.markdown("""
    <h1 style='text-align: center; color: #2C3E50;'>🏡 Bengaluru House Price Predictor</h1>
    <p style='text-align: center; font-size: 18px; color: grey;'>
        Enter property details to estimate market price using Machine Learning.
    </p>
""", unsafe_allow_html=True)

# ------------------------------------------
# SIDEBAR INPUTS
# ------------------------------------------
st.sidebar.header("📌 Property Details")

area_type = st.sidebar.selectbox(
    "Area Type",
    [col.split("area_type_")[1] for col in data_cols if col.startswith("area_type_")]
)

location = st.sidebar.selectbox(
    "Location",
    [col.split("location_")[1] for col in data_cols if col.startswith("location_")]
)

total_sqft = st.sidebar.number_input("Total Sqft", min_value=300, max_value=10000, step=50)
bath = st.sidebar.slider("Bathrooms", 1, 10, 2)
bhk = st.sidebar.slider("BHK", 1, 10, 2)


# ------------------------------------------
# PREDICT FUNCTION
# ------------------------------------------
def predict_price(area_type, location, total_sqft, bath, bhk):
    x = np.zeros(len(data_cols))

    # Log transform sqft
    log_sqft = np.log1p(total_sqft)
    x[data_cols.index('log_sqft')] = log_sqft

    # Numeric inputs
    x[data_cols.index('bath')] = bath
    x[data_cols.index('bhk')] = bhk

    # One-hot: area_type
    area_col = f"area_type_{area_type}"
    if area_col in data_cols:
        x[data_cols.index(area_col)] = 1

    # One-hot: location
    loc_col = f"location_{location}"
    if loc_col in data_cols:
        x[data_cols.index(loc_col)] = 1

    # Prediction
    return model.predict([x])[0]


# ------------------------------------------
# PREDICTION OUTPUT
# ------------------------------------------
if st.sidebar.button("Predict Price"):
    output = predict_price(area_type, location, total_sqft, bath, bhk)

    st.success(f"### 💰 Estimated Price: ₹{int(output * 100000):,}")

    st.markdown(f"""
        <div style='padding: 15px; border-radius: 10px; background-color:#F4F6F7; margin-top:20px'>
            <h4>🏠 Property Summary</h4>
            <ul>
                <li><b>Area Type:</b> {area_type}</li>
                <li><b>Location:</b> {location}</li>
                <li><b>Total Sqft:</b> {total_sqft}</li>
                <li><b>Bathrooms:</b> {bath}</li>
                <li><b>BHK:</b> {bhk}</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    

# ------------------------------------------
# CHARTS & DATA INSIGHTS
# ------------------------------------------

st.markdown("<h2 style='color:#2C3E50;'>📊 Data Insights</h2>", unsafe_allow_html=True)

# 1️⃣ PRICE DISTRIBUTION
st.subheader("1️⃣ Distribution of House Prices (in Lakhs)")
st.bar_chart(df['price'])

# 2️⃣ PRICE PER SQFT DISTRIBUTION
st.subheader("2️⃣ Distribution of Price per Sqft")
st.line_chart(df['price_per_sqft'])

# 3️⃣ TOP 10 LOCATIONS
st.subheader("3️⃣ Top 10 Most Common Locations")
top_locations = df['location'].value_counts().head(10)
st.bar_chart(top_locations)


# ------------------------------------------
# FOOTER
# ------------------------------------------
st.markdown("""
    <hr>
    <p style='text-align:center; color:grey;'>
        Built with ❤️ using Streamlit & Machine Learning
    </p>
""", unsafe_allow_html=True)
