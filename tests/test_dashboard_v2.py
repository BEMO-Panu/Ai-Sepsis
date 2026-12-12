from streamlit.testing.v1 import AppTest
from contextlib import closing
from conftest import ROOT
import xgb_dashboard
from xgb_simulator import ReplaySimulator


def test_v2_filters_are_presentation_only_and_selection_is_scoped(tmp_path,monkeypatch):
    path=tmp_path/'v2.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    assert not app.exception
    assert any('Research Prototype — Not for Clinical Use' in m.value for m in app.markdown)
    assert len(app.dataframe[0].value)==20
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    for _ in range(6):
        next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    with closing(ReplaySimulator(path)) as sim:
        admission=sim.snapshot()['admission_id']
    app.selectbox(key='ward-hospital').set_value('B').run()
    assert len(app.dataframe[0].value)==10
    assert set(app.dataframe[0].value['โรงพยาบาล'])=={'B'}
    assert any('p000001' in s.value for s in app.subheader)  # filters never change selected bed
    app.text_input(key='ward-search').set_value('p100002').run()
    assert app.dataframe[0].value['รหัสผู้ป่วย'].tolist()==['p100002']
    assert any('p000001' in s.value for s in app.subheader)
    app.text_input(key='ward-search').set_value('does-not-exist').run()
    assert app.dataframe[0].value.empty
    assert not app.exception
    app.text_input(key='ward-search').set_value('').run()
    app.selectbox(key='ward-hospital').set_value('ทั้งหมด').run()
    app.selectbox(key='ward-alert').set_value('กำลังแจ้งเตือน').run()
    assert set(app.dataframe[0].value['สถานะแจ้งเตือน'])=={'กำลังแจ้งเตือน'}
    with closing(ReplaySimulator(path)) as sim:
        snap=sim.snapshot()
        assert snap['admission_id']==admission
        assert snap['state']['current_hour']==6
        assert all(r['iculos']<=6 for b in snap['beds'] for r in b['trend'])
    assert not app.exception


def test_v2_top_five_match_exact_frozen_shap_and_trend_marker(tmp_path,monkeypatch):
    import json
    path=tmp_path/'shap.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    for _ in range(6):
        next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    with closing(ReplaySimulator(path)) as sim:
        result=sim.explain('p000001')
    expected=sorted(result['attributions'],key=lambda r:abs(r['contribution']),reverse=True)[:5]
    actual=app.dataframe[-1].value
    assert actual['ฟีเจอร์'].tolist()==[r['feature'] for r in expected]
    assert actual['การมีส่วนร่วมต่อโมเดล'].tolist()==[r['contribution'] for r in expected]
    assert len(actual)==5
    assert actual['คำอธิบายฟีเจอร์'].tolist()==[
        xgb_dashboard.FEATURE_THAI.get(r['feature'],xgb_dashboard.FEATURE_ENGLISH[r['feature']])
        for r in expected
    ]
    chart=json.loads(app.get('plotly_chart')[0].proto.spec)
    assert result['iculos']==6
    assert len(chart['data'])==1
    assert any(s.get('y0')==0.629168272018 for s in chart['layout']['shapes'])
    assert any(s.get('x0')==6 for s in chart['layout']['shapes'])
    assert not app.exception


def test_shap_missing_thai_description_displays_english(tmp_path,monkeypatch):
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',tmp_path/'english-shap.db')
    monkeypatch.setattr(xgb_dashboard,'FEATURE_THAI',{})
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=20).run()
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    assert not app.exception
    actual=app.dataframe[-1].value
    assert actual['คำอธิบายฟีเจอร์'].tolist()==[
        xgb_dashboard.FEATURE_ENGLISH[feature] for feature in actual['ฟีเจอร์']
    ]
    from xgb_predictor import FEATURES
    assert set(FEATURES)==set(xgb_dashboard.FEATURE_ENGLISH)
