import os
import re
from typing import List, Dict, Any, Optional

# Rich clinical synonyms mapped to exact dataset feature column names
SYNONYM_TO_FEATURE: Dict[str, str] = {
    "fever": "high_fever",
    "high temperature": "high_fever",
    "low-grade fever": "mild_fever",
    "low grade fever": "mild_fever",
    "slight fever": "mild_fever",
    "chest tightness": "chest_pain",
    "pain in chest": "chest_pain",
    "chest hurting": "chest_pain",
    "heart pain": "chest_pain",
    "breathing difficulty": "breathlessness",
    "difficulty breathing": "breathlessness",
    "shortness of breath": "breathlessness",
    "trouble breathing": "breathlessness",
    "can't breathe": "breathlessness",
    "breathless": "breathlessness",
    "throw up": "vomiting",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "migraine": "headache",
    "head hurting": "headache",
    "head hurts": "headache",
    "severe headache": "headache",
    "dizzy": "dizziness",
    "lightheaded": "dizziness",
    "faint": "dizziness",
    "vertigo": "spinning_movements",
    "rashes": "skin_rash",
    "red spots": "red_spots_over_body",
    "sniffles": "runny_nose",
    "stuffy nose": "congestion",
    "blocked nose": "congestion",
    "nasal discharge": "runny_nose",
    "swollen lymph nodes": "swelled_lymph_nodes",
    "swollen glands": "swelled_lymph_nodes",
    "sore throat": "throat_irritation",
    "throat hurts": "throat_irritation",
    "scratchy throat": "throat_irritation",
    "coughing": "cough",
    "diarrhea": "diarrhoea",
    "loose motion": "diarrhoea",
    "loose motions": "diarrhoea",
    "watery stool": "diarrhoea",
    "tiredness": "fatigue",
    "exhaustion": "fatigue",
    "feeling tired": "fatigue",
    "weakness": "fatigue",
    "not hungry": "loss_of_appetite",
    "no appetite": "loss_of_appetite",
    "stomach ache": "stomach_pain",
    "tummy ache": "stomach_pain",
    "stomach cramps": "abdominal_pain",
    "belly ache": "belly_pain",
    "body ache": "muscle_pain",
    "body aches": "muscle_pain",
    "muscle ache": "muscle_pain",
    "muscle aches": "muscle_pain",
    "sore muscles": "muscle_pain",
    "feeling cold": "chills",
    "red eyes": "redness_of_eyes",
    "watery eyes": "watering_from_eyes",
    "jaundice": "yellowish_skin",
    "yellow skin": "yellowish_skin",
    "yellow eyes": "yellowing_of_eyes",
    "burning urination": "burning_micturition",
    "painful urination": "burning_micturition",
    "heart racing": "fast_heart_rate",
    "rapid heartbeat": "fast_heart_rate",
    "blurry vision": "blurred_and_distorted_vision",
    "blurred vision": "blurred_and_distorted_vision",
    "blood in cough": "blood_in_sputum",
    "coughing up blood": "blood_in_sputum",
    "joint ache": "joint_pain",
    "joints hurting": "joint_pain",
    "itchy skin": "itching",
    "itchiness": "itching",
    "sweating heavily": "sweating",
    "night sweats": "sweating",
    "feeling sick": "malaise",
    "unwell": "malaise",
    "heartburn": "acidity",
    "acid reflux": "acidity",
    "frequent urination": "polyuria",
    "neck stiffness": "stiff_neck",
}

CONDITION_PATTERNS: Dict[str, List[str]] = {
    "heart_disease": ["heart disease", "cardiac", "heart problem", "coronary", "heart condition", "bypass", "stent"],
    "copd": ["copd", "chronic obstructive", "emphysema"],
    "diabetes": ["diabetes", "diabetic", "high sugar", "blood sugar", "sugar problem"],
    "hypertension": ["hypertension", "high bp", "high blood pressure", "bp problem"],
    "asthma": ["asthma", "asthmatic", "inhaler"],
}

_DATASET_FEATURES: Optional[List[str]] = None


def get_dataset_features() -> List[str]:
    """Loads all 132 dataset symptom column names from the cached model bundle or CSV."""
    global _DATASET_FEATURES
    if _DATASET_FEATURES is not None:
        return _DATASET_FEATURES

    bundle_path = os.path.join(os.path.dirname(__file__), "../models/hybrid_rf_bundle.pkl")
    if os.path.exists(bundle_path):
        try:
            import joblib
            _, feature_cols, _, _, _ = joblib.load(bundle_path)
            _DATASET_FEATURES = list(feature_cols)
            return _DATASET_FEATURES
        except Exception:
            pass

    _DATASET_FEATURES = sorted(set(SYNONYM_TO_FEATURE.values()))
    return _DATASET_FEATURES


def normalize_symptom_name(raw_name: str) -> str:
    """Maps any free-text symptom phrase to the exact dataset feature column name."""
    cleaned = re.sub(r"\s+", " ", raw_name.lower().strip().replace("_", " "))
    if cleaned in SYNONYM_TO_FEATURE:
        return SYNONYM_TO_FEATURE[cleaned]
    snake = cleaned.replace(" ", "_")
    if snake in SYNONYM_TO_FEATURE:
        return SYNONYM_TO_FEATURE[snake]
    return snake


def _extract_severity(text_lower: str, start_idx: int, end_idx: int) -> str:
    """Inspects a window around the matched symptom for severity cues."""
    window = text_lower[max(0, start_idx - 25):min(len(text_lower), end_idx + 25)]
    if re.search(r"\b(severe|intense|extreme|unbearable|terrible|very bad|sharp|heavy|high)\b", window):
        return "severe"
    if re.search(r"\b(mild|slight|light|little|minor|low)\b", window):
        return "mild"
    return "moderate"


def _extract_duration_days(text_lower: str, end_idx: int) -> int:
    """Extracts duration in days from context following a symptom (or anywhere in short replies)."""
    context_after = text_lower[end_idx:end_idx + 45]
    for scope in (context_after, text_lower):
        m = re.search(r"(?:since|for|past|last|lasting)?\s*(\d+)\s*(day|days|week|weeks|month|months)\b", scope)
        if m:
            val = int(m.group(1))
            unit = m.group(2)
            if unit.startswith("week"):
                return val * 7
            if unit.startswith("month"):
                return val * 30
            return val
        if "yesterday" in scope:
            return 2
    return 1


def extract_symptoms(text: str) -> List[Dict[str, Any]]:
    """Extracts symptoms across all 132 dataset features + clinical synonyms with severity & duration."""
    text_lower = text.lower()
    detected_map: Dict[str, Dict[str, Any]] = {}

    # Build ordered phrase -> feature_key pairs (longest phrases first to avoid partial shadowing)
    phrase_pairs: List[tuple[str, str]] = []
    for phrase, feat in SYNONYM_TO_FEATURE.items():
        phrase_pairs.append((phrase, feat))
    for feat in get_dataset_features():
        readable = feat.replace("_", " ")
        phrase_pairs.append((readable, feat))
    phrase_pairs.sort(key=lambda x: len(x[0]), reverse=True)

    for phrase, symptom_key in phrase_pairs:
        if symptom_key in detected_map:
            continue
        match = re.search(r"\b" + re.escape(phrase) + r"\b", text_lower)
        if match:
            severity = _extract_severity(text_lower, match.start(), match.end())
            days = _extract_duration_days(text_lower, match.end())
            # Special case: mild fever maps to mild_fever
            final_key = "mild_fever" if (symptom_key == "high_fever" and severity == "mild") else symptom_key
            detected_map[final_key] = {
                "name": final_key,
                "days": days,
                "severity": severity,
            }

    return list(detected_map.values())


def extract_age(text: str) -> Optional[int]:
    """Extracts patient age while ignoring duration numbers like '3 days' or '2 weeks'."""
    cleaned = re.sub(r"\b\d+\s*(?:day|days|week|weeks|month|months|hrs?|hours?)\b", "", text.lower())
    patterns = [
        r"\b(?:i am|i'm|age is|aged|age)\s*(\d{1,3})\b",
        r"\b(\d{1,3})\s*(?:years?\s*old|yrs?\s*old|yrs|yo)\b",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned)
        if m:
            age = int(m.group(1))
            if 1 <= age <= 120:
                return age
    # Bare number fallback only if the entire message is essentially a number (e.g., user replying "45")
    bare = cleaned.strip()
    if bare.isdigit():
        age = int(bare)
        if 1 <= age <= 120:
            return age
    return None


def extract_existing_conditions(text: str) -> List[str]:
    """Extracts known chronic comorbidities from free text."""
    text_lower = text.lower()
    found: List[str] = []
    for cond_key, phrases in CONDITION_PATTERNS.items():
        if any(re.search(r"\b" + re.escape(p) + r"\b", text_lower) for p in phrases):
            found.append(cond_key)
    return found
