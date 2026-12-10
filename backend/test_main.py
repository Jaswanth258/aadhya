import pytest
from main import analyze_symptoms, health
from models import AnalyzeRequest
from services.nlp_engine import extract_symptoms
from services.risk_scorer import compute_risk

def test_nlp_extraction():
    symptoms = extract_symptoms("I have a severe headache and I'm feeling dizzy")
    symptom_names = [s["name"] for s in symptoms]
    assert "headache" in symptom_names
    assert "dizziness" in symptom_names

def test_risk_scorer():
    # high_fever (20) + chest_pain (35) = 55 (HIGH risk)
    result = compute_risk(["high_fever", "chest_pain"])
    assert result["risk_score"] == 55
    assert result["risk_level"] == "HIGH"

def test_analyze_endpoint():
    req = AnalyzeRequest(text="I can't breathe and my chest hurts", language="en")
    data = analyze_symptoms(req)
    assert data.risk_level in ["HIGH", "CRITICAL"]
    assert len(data.detected_symptoms) > 0
    assert data.risk_score >= 50

def test_health():
    res = health()
    assert res == {"status": "ok"}
