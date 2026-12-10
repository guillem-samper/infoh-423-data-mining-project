import streamlit as st
from project_app.theme import apply_app_theme


st.set_page_config(page_title="Project Overview", layout="wide")
apply_app_theme()
st.title("Project Overview")
st.write("Choose a project workstream from the sidebar.")

left, middle, right = st.columns(3)
with left:
    st.page_link("pages/1_Rule_Mining.py", label="Rule mining")
with middle:
    st.page_link("pages/2_Data_Quality.py", label="Data quality")
with right:
    st.page_link("pages/3_Daily_Sales_Forecasting.py", label="Daily sales forecasting")