"""Headless tests of the Streamlit app using Streamlit's built-in AppTest runner."""

import pytest
from streamlit.testing.v1 import AppTest

from config import config as cfg

APP_FILE = str(cfg.PROJECT_ROOT / "app.py")


def open_page(page_name: str) -> AppTest:
    app = AppTest.from_file(APP_FILE, default_timeout=180)
    app.run()
    app.sidebar.radio[0].set_value(page_name).run()
    return app


@pytest.mark.parametrize("page_name", ["Dashboard", "Model Performance", "About"])
def test_pages_render_without_errors(page_name):
    app = open_page(page_name)
    assert not app.exception, app.exception
    assert app.title[0].value  # every page has a title


def test_classification_page_runs_a_prediction():
    trained = [key for key, settings in cfg.MODELS.items() if settings["path"].exists()]
    if not trained or not cfg.SPLITS_CSV.exists():
        pytest.skip("trained model or splits not available")

    app = open_page("Image Classification")
    app.main.radio[1].set_value("Use a test-set image").run()   # image source
    app.main.button[0].click().run()                             # "Run prediction"

    assert not app.exception, app.exception
    assert not app.error, [e.value for e in app.error]
    page_text = " ".join(m.value for m in app.markdown)
    assert "Predicted dataset category" in page_text
    assert "Model confidence" in page_text
