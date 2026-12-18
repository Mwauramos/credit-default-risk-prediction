from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_streamlit_app_loads():
    root=Path(__file__).resolve().parents[1]
    if not ((root/"models/final_model.joblib").exists() and (root/"data/processed/credit_clients.csv").exists()):
        return
    at=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=45).run()
    assert not at.exception
    assert any(t.value.startswith("Credit Default Risk") for t in at.title)
    at.button[0].click().run()
    assert not at.exception
    assert any("probability" in m.label.lower() for m in at.metric)
