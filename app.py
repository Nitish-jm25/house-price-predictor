import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="Housing Price Dashboard",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 Housing Price Prediction Dashboard")

# Load Dataset
df = pd.read_csv("Housing.csv")

# Dataset Preview
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Model Training
X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]
y = df["price"]

model = LinearRegression()
model.fit(X, y)

# Sidebar Inputs
st.sidebar.header("House Details")

area = st.sidebar.number_input(
    "Area (sq ft)",
    min_value=500,
    max_value=20000,
    value=5000
)

bedrooms = st.sidebar.slider(
    "Bedrooms",
    1,
    10,
    3
)

bathrooms = st.sidebar.slider(
    "Bathrooms",
    1,
    10,
    2
)

stories = st.sidebar.slider(
    "Stories",
    1,
    5,
    2
)

parking = st.sidebar.slider(
    "Parking Spaces",
    0,
    5,
    1
)

# Prediction
prediction = model.predict(
    [[area, bedrooms, bathrooms, stories, parking]]
)[0]

st.subheader("Predicted House Price")

st.success(f"₹ {prediction:,.0f}")

# KPI Metrics
col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Price",
    f"₹ {df['price'].mean():,.0f}"
)

col2.metric(
    "Maximum Price",
    f"₹ {df['price'].max():,.0f}"
)

col3.metric(
    "Total Houses",
    len(df)
)

# Visualizations
st.subheader("Price vs Area")

fig1 = px.scatter(
    df,
    x="area",
    y="price",
    color="bedrooms",
    title="Price vs Area"
)

st.plotly_chart(fig1, use_container_width=True)

st.subheader("Average Price by Bedrooms")

bedroom_avg = (
    df.groupby("bedrooms")["price"]
    .mean()
    .reset_index()
)

fig2 = px.bar(
    bedroom_avg,
    x="bedrooms",
    y="price",
    title="Average Price by Bedrooms"
)

st.plotly_chart(fig2, use_container_width=True)

# Download Prediction
result = pd.DataFrame([{
    "Area": area,
    "Bedrooms": bedrooms,
    "Bathrooms": bathrooms,
    "Stories": stories,
    "Parking": parking,
    "Predicted Price": int(prediction)
}])

st.download_button(
    "📥 Download Prediction",
    result.to_csv(index=False),
    file_name="housing_prediction.csv",
    mime="text/csv"
)