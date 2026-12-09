from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from dagster_data_mining.load_config import settings


st.set_page_config(page_title="Data Quality", layout="wide")
st.title("Stream 1: Data quality")

report_path = settings.paths.data_quality_output_dir / "data_quality_dashboard.html"
if not report_path.is_file():
    st.info("No data-quality report is available yet. Materialize the data_quality_dashboard asset in Dagster.")
    st.link_button("Open Dagster", "http://localhost:3000")
else:
    report_html = report_path.read_text(encoding="utf-8")
    st.caption(f"Latest report: {report_path}")
    st.download_button("Download report", report_html, file_name=report_path.name, mime="text/html")
    components.html(report_html, height=1000, scrolling=True)