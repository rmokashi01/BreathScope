"""Headless smoke test of every page of the Streamlit app (streamlit.testing).

For every dataset found in data/ (BIDMC is included in the repository; CapnoBase and WESAD are
added by the user, see data/README.md) it runs the analysis on the first recording and opens
each page of the app.

Run:  python -m pytest tests/test_app.py      (or: python tests/test_app.py)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from breathscope.io_data import list_records  # noqa: E402

APP = os.path.join(ROOT, "app.py")
PAGES = ["Overview", "Method guide", "Analysis", "Compare and recommend", "Patient files",
         "Validation results", "About"]


def _visit_all_pages(at, label):
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"{label} / {page}: {at.exception}"
    print("ok:", label, "| metrics:", [m.value for m in at.metric][:4])


def test_app_pages():
    from streamlit.testing.v1 import AppTest

    datasets = [s for s in ("CapnoBase", "BIDMC", "WESAD") if list_records(s)]
    at = AppTest.from_file(APP, default_timeout=600)
    at.run()
    assert not at.exception, at.exception
    _visit_all_pages(at, "no analysis yet")
    for ds in datasets:
        at.sidebar.radio[0].set_value("Analysis").run()
        at.sidebar.selectbox[0].set_value(ds).run()     # dataset; the first recording stays selected
        at.sidebar.button[0].click().run()             # "Run analysis" with the default methods
        assert not at.exception, f"{ds}: {at.exception}"
        _visit_all_pages(at, ds)


if __name__ == "__main__":
    test_app_pages()
    print("app smoke test passed")
