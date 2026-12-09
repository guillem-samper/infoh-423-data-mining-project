import streamlit as st
from project_app.theme import apply_app_theme


st.set_page_config(page_title="Daily Sales Forecasting", layout="wide")
apply_app_theme()
st.title("Stream 3: Daily sales forecasting")
st.info("The forecasting workstream is still in progress. This page is reserved for its future dashboard.")