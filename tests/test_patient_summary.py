import copy
import json
import ssl
import socket
import pytest
from contextlib import closing
from io import BytesIO
from streamlit.testing.v1 import AppTest
from conftest import ROOT
import xgb_dashboard
from xgb_simulator import ReplaySimulator, demo_patient_specs
from patient_summary import build_facts, context_key, summarize, GeminiProvider
from patient_summary import generate_narrative, google_error_message
from patient_summary import GeminiResponseError


@pytest.mark.parametrize('paragraphs, accepted', [
    ([{'text':'คะแนนปัจจุบัน 0.109061 ต่ำกว่าเกณฑ์', 'evidence':['xgb']}], True),
    ([{'text':'คะแนนปัจจุบัน 0.9', 'evidence':['xgb']}], False),
    ([{'text':'คะแนนต่ำกว่าเกณฑ์', 'evidence':['unknown']}], False),
])
def test_narrative_uses_source_numbers_and_references(paragraphs, accepted):
    def transport(request, timeout, context):
        assert timeout == 60
        payload=json.loads(request.data)
        assert 'paragraphs' in payload['generationConfig']['responseSchema']['properties']
        response={'candidates':[{'finishReason':'STOP','content':{'parts':[
            {'text':json.dumps({'paragraphs':paragraphs})}]}}]}
        return BytesIO(json.dumps(response).encode())
    provider=GeminiProvider('test',transport=transport)
    facts={'xgb':'คะแนน 0.109061 ต่ำกว่าเกณฑ์'}
    if accepted:
        assert provider.describe(facts)==paragraphs
    else:
        with pytest.raises(GeminiResponseError): provider.describe(facts)


@pytest.mark.parametrize('reason, message', [
    (TimeoutError('secret-key'), 'หมดเวลารอคำตอบ'),
    (socket.gaierror('secret-key'), 'DNS'),
    (ssl.SSLCertVerificationError('secret-key'), 'ใบรับรอง HTTPS'),
    (ConnectionResetError('secret-key'), 'เครือข่าย'),
])
def test_narrative_reports_safe_network_diagnostics(reason, message):
    from urllib.error import URLError

    def transport(request, timeout, context):
        raise URLError(reason)

    result = generate_narrative(GeminiProvider('secret-key', transport=transport), {'xgb': 'test'})
    assert message in result['error'] and 'secret-key' not in result['error']


@pytest.mark.parametrize('body, expected', [
    ({'candidates':[]}, 'GEMINI_EMPTY_RESPONSE'),
    ({'candidates':[{'finishReason':'MAX_TOKENS'}]}, 'GEMINI_MAX_TOKENS'),
    ({'candidates':[{'content':{'parts':[{'text':'secret-key'}]}}]}, 'GEMINI_INVALID_JSON'),
    ({'candidates':[{'content':{'parts':[{'text':'{"order":["invented"]}'}]}}]}, 'GEMINI_INVALID_FACTS'),
])
def test_gemini_response_failures_have_safe_diagnostics(body, expected):
    def transport(request, timeout, context):
        assert json.loads(request.data)['generationConfig']['thinkingConfig']=={'thinkingBudget':0}
        return BytesIO(json.dumps(body).encode())
    with pytest.raises(GeminiResponseError) as exc:
        GeminiProvider('secret-key', model='gemini-2.5-flash', transport=transport).order({'connection':'test'})
    assert expected in str(exc.value) and 'secret-key' not in str(exc.value)


@pytest.mark.parametrize('body, expected', [
    ({'details':[{'reason':'API_KEY_INVALID'}], 'message':'secret-key'}, 'API_KEY_INVALID'),
    ({'details':[{'reason':'SERVICE_DISABLED'}]}, 'Generative Language API'),
    ({'status':'FAILED_PRECONDITION'}, 'FAILED_PRECONDITION'),
    ({'message':'Invalid generationConfig responseSchema secret-key'}, 'รูปแบบคำขอ'),
    ({}, 'HTTP 400'),
])
def test_google_error_detail_is_actionable_without_leaking_credentials(body, expected):
    from urllib.error import HTTPError
    error=HTTPError('https://example.test/secret-key',400,'secret-key',None,
                    BytesIO(json.dumps({'error':body}).encode()))
    message=google_error_message(error)
    assert expected in message and 'secret-key' not in message


def test_snapshot_summary_is_read_only_scoped_and_no_future(tmp_path):
    with closing(ReplaySimulator(tmp_path/'summary.db',specs=demo_patient_specs(4),enable_sirs=True)) as sim:
        sim.start();sim.step()
        bed=sim.snapshot()['beds'][0]
        before=list(sim.con.iterdump())
        facts=build_facts(bed)
        assert 'ข้อมูล' in facts['missing']
        changed=copy.deepcopy(bed)
        changed['trend'].append({'iculos':999,'score_raw':.999999})
        assert build_facts(changed)==facts
        other=copy.deepcopy(bed);other['admission_id']='other'
        assert context_key('db',bed,facts)!=context_key('db',other,facts)
        other['admission_id']=bed['admission_id'];other['patient_id']='other'
        assert context_key('db',bed,facts)!=context_key('db',other,facts)
        assert list(sim.con.iterdump())==before


def test_provider_request_and_no_free_text_output():
    facts={'a':'คะแนน 0.5','b':'ข้อมูลขาด'}
    def transport(request, timeout, context):
        import ssl
        assert context.check_hostname
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.get_ca_certs()
        assert timeout==20
        assert '/models/gemini-3.8-flash:generateContent' in request.full_url
        assert request.full_url.startswith('https://generativelanguage.googleapis.com/')
        assert 'secret' not in request.full_url
        assert json.loads(request.data)['generationConfig']['responseMimeType']=='application/json'
        return BytesIO(json.dumps({'candidates':[{'content':{'parts':[{'text':'{"order":["b","a"]}'}]}}]}).encode())
    result=summarize(facts,GeminiProvider('secret',transport=transport))
    assert result['lines']==['ข้อมูลขาด','คะแนน 0.5']
    class Bad:
        def order(self, facts): return ['invented diagnosis']
    assert summarize(facts,Bad())==summarize(facts)
    class Failure:
        def order(self, facts): raise TimeoutError('secret')
    assert summarize(facts,Failure())==summarize(facts)


def test_ui_automatically_summarizes_once_per_hour_without_writes(tmp_path,monkeypatch):
    import time
    monkeypatch.setenv('GEMINI_API_KEY','fake-test-key')
    calls=[]
    monkeypatch.setattr(GeminiProvider,'describe',lambda self,facts: calls.append(facts) or [{'text':' '.join(facts.values()), 'evidence':list(facts)}])
    path=tmp_path/'ui-summary.db'
    monkeypatch.setattr(xgb_dashboard,'DEFAULT_SIM_DB',path)
    app=AppTest.from_file(str(ROOT/'dashboard.py'),default_timeout=30).run()
    assert not calls
    app.sidebar.checkbox[0].uncheck().run()
    next(b for b in app.button if b.label=='เริ่มจำลอง').click().run()
    next(b for b in app.button if b.label=='ชั่วโมงถัดไป').click().run()
    with closing(ReplaySimulator(path)) as sim: before=list(sim.con.iterdump())
    for _ in range(20):
        app.run()
        if any('Gemini สรุป' in c.value for c in app.caption): break
        time.sleep(.05)
    assert len(calls)==1 and not app.exception
    assert any('Gemini สรุป' in c.value for c in app.caption)
    app.run(); assert len(calls)==1
    with closing(ReplaySimulator(path)) as sim: assert list(sim.con.iterdump())==before
    next(b for b in app.button if b.label=='เริ่ม admission ใหม่').click().run()
    assert not any('Gemini สรุป' in c.value for c in app.caption)
    assert len(calls)==1


@pytest.mark.parametrize('wrapped_timeout', [False, True])
def test_connection_retries_metadata_request_without_generation(wrapped_timeout):
    from urllib.error import URLError
    attempts = []

    def transport(request, timeout, context):
        attempts.append(request)
        assert request.get_method() == 'GET'
        assert request.data is None
        assert request.full_url.endswith('/models/gemini-3.8-flash')
        assert 'test-secret' not in request.full_url
        assert request.get_header('X-goog-api-key') == 'test-secret'
        assert timeout == 8
        if len(attempts) == 1:
            error = TimeoutError()
            raise URLError(error) if wrapped_timeout else error
        return BytesIO(b'{"supportedGenerationMethods":["generateContent"]}')

    GeminiProvider('test-secret', transport=transport).check_connection()
    assert len(attempts) == 2


def test_connection_form_tests_key_without_patient_data_and_disconnects(tmp_path, monkeypatch):
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.setattr(xgb_dashboard, 'DEFAULT_SIM_DB', tmp_path/'connect.db')
    calls=[]
    def reply(self):
        calls.append(self.model)
        assert self.api_key == 'test-only-secret'
    monkeypatch.setattr(GeminiProvider, 'check_connection', reply)
    app=AppTest.from_file(str(ROOT/'dashboard.py'), default_timeout=30).run()
    app.text_input(key='gemini-key-input').set_value('test-only-secret')
    next(b for b in app.button if b.label=='เชื่อมต่อและทดสอบ Gemini').click().run()
    assert not app.exception
    assert len(calls) == 1
    assert any(m.value.startswith('เชื่อมต่อ Gemini สำเร็จ') for m in app.markdown)
    assert app.metric[0].value=='รอข้อมูล'
    next(b for b in app.button if b.label=='ยกเลิกการเชื่อมต่อ Gemini').click().run()
    assert not app.exception
    assert app.text_input(key='gemini-key-input').value==''
    assert app.session_state['gemini-disconnected'] is True


@pytest.mark.parametrize('failure, message', [
    ('quota', 'โควตา'), ('certificate', 'ใบรับรอง'), ('dns', 'DNS'), ('timeout', 'หมดเวลา')])
def test_connection_failure_does_not_expose_key(tmp_path, monkeypatch, failure, message):
    from urllib.error import HTTPError, URLError
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.setattr(xgb_dashboard, 'DEFAULT_SIM_DB', tmp_path/'bad-connect.db')
    def fail(self):
        if failure == 'certificate':
            raise URLError(ssl.SSLCertVerificationError('test-secret'))
        if failure == 'dns':
            raise URLError(socket.gaierror('test-secret'))
        if failure == 'timeout':
            raise TimeoutError('test-secret')
        raise HTTPError('https://example.test/test-secret', 429, 'test-secret', None, None)
    monkeypatch.setattr(GeminiProvider, 'check_connection', fail)
    app=AppTest.from_file(str(ROOT/'dashboard.py'), default_timeout=30).run()
    app.text_input(key='gemini-key-input').set_value('test-secret')
    next(b for b in app.button if b.label=='เชื่อมต่อและทดสอบ Gemini').click().run()
    assert not app.exception
    text=' '.join(m.value for m in app.markdown)
    assert message in text and 'test-secret' not in text
