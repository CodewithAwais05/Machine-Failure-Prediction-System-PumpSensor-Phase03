from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_phase03_dashboard_renders():
    app = Path(__file__).with_name("_phase03_smoke_app.py")
    at = AppTest.from_file(str(app)).run(timeout=30)

    assert not at.exception
    assert any("Deep learning / Phase-03" in item.value for item in at.title)

    architecture = next(
        item for item in at.selectbox if item.label == "Model architecture"
    )
    assert architecture.options == ["ANN", "KNN"]
    assert architecture.value is None

    assert any(
        item.label == "Train selected model + compare baselines"
        for item in at.button
    )
