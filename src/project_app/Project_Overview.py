import streamlit as st


st.set_page_config(page_title="Data Mining Project", layout="wide")
st.title("Data Mining Project")
st.write("Choose a project workstream from the sidebar.")

left, middle, right = st.columns(3)
with left:
    st.page_link("pages/1_Data_Mining.py", label="Data mining")
with middle:
    st.page_link("pages/2_Data_Quality.py", label="Data quality")
with right:
    st.page_link("pages/3_Daily_Sales_Forecasting.py", label="Daily sales forecasting")