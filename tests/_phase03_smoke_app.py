import streamlit as st

import src.phase03_ui as phase03_ui

phase03_ui._dataset_info = lambda path, mtime: {
    "rows": 100,
    "features": ["sensor_00", "sensor_01"],
    "details": {"target": "breakdown_flag", "horizon_minutes": 1440, "test_start": "2020-01-01"},
    "medians": {"sensor_00": 0.0, "sensor_01": 0.0},
}
phase03_ui.render_phase03_view()
