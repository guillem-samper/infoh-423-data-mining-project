import streamlit as st
from dagster_data_mining.load_config import settings
from project_app.demand_outlook_view import render_demand_outlook
from project_app.theme import apply_app_theme


st.set_page_config(page_title="Daily Sales Forecasting", layout="wide")
apply_app_theme()
render_demand_outlook(settings.paths.sales_forecasting_output_dir)