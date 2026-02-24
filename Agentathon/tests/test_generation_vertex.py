import os
import sys
import uuid
from types import SimpleNamespace

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app.generation as generation


class FakePredictions:
    def __init__(self, predictions):
        self.predictions = predictions


class FakeClient:
    def predict(self, endpoint, instances, parameters=None):
        # Return object with predictions list
        return FakePredictions([{"content": "Vertex: this is the generated answer."}])


def test_vertex_generation_success(monkeypatch):
    os.environ['USE_GEMINI'] = '1'
    os.environ['GOOGLE_CLOUD_PROJECT'] = 'test-project'
    os.environ['GEMINI_MODEL_RESOURCE'] = 'projects/test-project/locations/us-central1/models/fake-model'

    monkeypatch.setattr(generation, '_HAS_GENAI', False)
    monkeypatch.setattr(generation, '_HAS_AIPLATFORM', True)

    # Inject fake aiplatform client
    fake_gapic = SimpleNamespace()
    fake_gapic.gapic = SimpleNamespace(PredictionServiceClient = lambda: FakeClient())
    # generation module imports aiplatform at top-level; set attr with raising=False to allow creating it
    monkeypatch.setattr(generation, 'aiplatform', fake_gapic, raising=False)

    docs = [{"text": "Doc about support.", "metadata": {"source": "manual.pdf"}}]
    out = generation.generate_answer("Do you have support?", docs, msme_name="ACME")

    assert out['text'].startswith("Vertex:")
    assert out['should_escalate'] is False
    assert out['confidence'] == 0.9


def test_vertex_explicit_flag(monkeypatch):
    # When USE_VERTEX is explicitly set, the Vertex path should be used even if USE_GEMINI not set
    monkeypatch.setenv('USE_VERTEX', '1')
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'test-project')
    monkeypatch.setenv('GEMINI_MODEL_RESOURCE', 'projects/test-project/locations/us-central1/models/fake-model')

    monkeypatch.setattr(generation, '_HAS_GENAI', False)
    monkeypatch.setattr(generation, '_HAS_AIPLATFORM', True)

    fake_gapic = SimpleNamespace()
    fake_gapic.gapic = SimpleNamespace(PredictionServiceClient = lambda: FakeClient())
    monkeypatch.setattr(generation, 'aiplatform', fake_gapic, raising=False)

    docs = [{"text": "Doc about pricing.", "metadata": {"source": "pricing.pdf"}}]
    out = generation.generate_answer("What is the price?", docs, msme_name="ACME")

    assert out['text'].startswith("Vertex:")
    assert out['should_escalate'] is False
    assert out['confidence'] == 0.9


def test_vertex_escalation(monkeypatch):
    monkeypatch.setenv('USE_VERTEX', '1')
    monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'test-project')
    monkeypatch.setenv('GEMINI_MODEL_RESOURCE', 'projects/test-project/locations/us-central1/models/fake-model')

    monkeypatch.setattr(generation, '_HAS_GENAI', False)
    monkeypatch.setattr(generation, '_HAS_AIPLATFORM', True)

    class EscalateClient(FakeClient):
        def predict(self, endpoint, instances, parameters=None):
            return FakePredictions([{"content": "I need a human expert to help."}])

    fake_gapic = SimpleNamespace()
    fake_gapic.gapic = SimpleNamespace(PredictionServiceClient = lambda: EscalateClient())
    monkeypatch.setattr(generation, 'aiplatform', fake_gapic, raising=False)

    docs = [{"text": "Complex policy.", "metadata": {"source": "policy.pdf"}}]
    out = generation.generate_answer("Ambiguous question", docs, msme_name="ACME")

    assert out['should_escalate'] is True
    assert 'I need a human expert to help' in out['text']
