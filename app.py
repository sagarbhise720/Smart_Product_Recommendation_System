import streamlit as st
import pandas as pd

# Page title
st.title("🛒 NexCart Product Recommendation System")

# Read dataset
products = pd.read_csv("data/products.csv")

# Display dataset
st.write("### Product Dataset")
st.dataframe(products)