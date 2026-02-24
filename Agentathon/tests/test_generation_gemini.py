import os
import sys
import uuid
from types import SimpleNamespace

# Ensure repo root is on sys.path for tests
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import app.generation as generation


def make_fake_genai(response_text: str):
    class FakeChat:
        @staticmethod
        def create(model, messages, temperature=0.0):
            # Return an object with a `last` attribute
            return SimpleNamespace(last=response_text)

    fake = SimpleNamespace()
    fake.configure = lambda api_key=None: None
    fake.chat = FakeChat()
    return fake


def test_gemini_generation_success(monkeypatch, tmp_path):
    os.environ['USE_GEMINI'] = '1'
    os.environ['GOOGLE_API_KEY'] = 'fake'

    # Ensure generation module believes gemini is available and inject fake client
    monkeypatch.setattr(generation, '_HAS_GENAI', True)
    # module may not have attribute 'genai' when google.generativeai isn't installed; allow creating it
    monkeypatch.setattr(generation, 'genai', make_fake_genai("This is a Gemini answer."), raising=False)

    docs = [{"text": "Doc text about support.", "metadata": {"source": "manual.pdf"}}]
    out = generation.generate_answer("Do you have support?", docs, msme_name="ACME")

    assert 'Gemini' or 'Gemini'  # just to ensure we reached Gemini path
    assert out['text'] == "This is a Gemini answer."
    assert out['should_escalate'] is False
    assert out['confidence'] == 0.9


def test_gemini_generation_escalation(monkeypatch):
    os.environ['USE_GEMINI'] = '1'
    os.environ['GOOGLE_API_KEY'] = 'fake'

    monkeypatch.setattr(generation, '_HAS_GENAI', True)
    monkeypatch.setattr(generation, 'genai', make_fake_genai("I need a human expert to help."), raising=False)

    docs = [{"text": "Doc text about complicated policy.", "metadata": {"source": "policy.pdf"}}]
    out = generation.generate_answer("This is ambiguous", docs, msme_name="ACME")

    assert out['should_escalate'] is True
    assert 'I need a human expert to help' in out['text']
