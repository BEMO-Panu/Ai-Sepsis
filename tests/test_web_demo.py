from io import BytesIO
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from web_demo_data import ensure_demo_sources


def test_demo_download_is_verified_and_retry_preserves_existing_files(tmp_path):
    entries = json.loads((ROOT / 'web_demo_sources.json').read_text())
    broken = entries[0]['path']

    def bad_transport(url, **kwargs):
        relative = url.split('/training/', 1)[1]
        return BytesIO(b'bad response' if relative == broken else (ROOT / relative).read_bytes())

    with pytest.raises(ValueError, match='SHA256'):
        ensure_demo_sources(tmp_path, bad_transport)
    assert not (tmp_path / broken).exists()

    def transport(url, **kwargs):
        return BytesIO((ROOT / url.split('/training/', 1)[1]).read_bytes())

    assert ensure_demo_sources(tmp_path, transport) == 24
    original = (tmp_path / broken).read_bytes()
    (tmp_path / broken).write_bytes(b'local change')
    with pytest.raises(ValueError, match='SHA256'):
        ensure_demo_sources(tmp_path, transport)
    assert (tmp_path / broken).read_bytes() == b'local change'
    assert original == (ROOT / broken).read_bytes()


def open_demo():
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30).run()
    next(b for b in app.button if b.label == 'เปิด Interactive Demo').click().run()
    assert not app.exception and not app.error
    return app


def test_web_visitors_have_independent_simulation_and_clock(monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    first = open_demo()
    second = open_demo()
    first_path = Path(first.session_state['xgb-db-path'])
    second_path = Path(second.session_state['xgb-db-path'])
    assert first_path.parent != second_path.parent
    assert not any(field.label == 'ฐานข้อมูลจำลองแยก' for field in first.text_input)
    next(b for b in first.button if b.label == 'เริ่มจำลอง').click().run()
    next(b for b in first.button if b.label == 'ชั่วโมงถัดไป').click().run()
    second.run()
    from contextlib import closing
    from xgb_simulator import ReplaySimulator
    with closing(ReplaySimulator(first_path)) as sim:
        snapshot = sim.snapshot()
        assert snapshot['state']['current_hour'] == 1
        assert next(b for b in snapshot['beds'] if b['patient_id'] == 'p000001')['current_icu_hour'] == 1
        for bed in snapshot['beds']:
            assert all(row['iculos'] <= 1 for row in bed['trend'])
            assert bed['current_icu_hour'] == (1 if bed['trend'] else None)
    with closing(ReplaySimulator(second_path)) as sim:
        assert all(b['current_icu_hour'] is None for b in sim.snapshot()['beds'])
    assert not first.exception and not second.exception
