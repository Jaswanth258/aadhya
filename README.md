# 🏥 Aadhya (HealthTriage AI)
> **Multilingual Conversational Medical Intake & Clinical Risk Stratification Platform**

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%2018%20%7C%20TypeScript-61DAFB.svg?style=flat&logo=react)](https://react.dev/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%202.5%20Flash-4285F4.svg?style=flat&logo=google)](https://deepmind.google/technologies/gemini/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Random%20Forest%20Classifier-F7931E.svg?style=flat&logo=scikitlearn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 📌 Executive Overview

**Aadhya** is an intelligent healthcare triage and diagnostic decision support system built specifically for rural, community, and underserved healthcare settings. In regions with acute doctor shortages, rural patients often experience delayed care due to literacy barriers and regional language isolation. 

Aadhya solves this through:
1. **Multimodal, Multilingual Intake**: Patients describe symptoms naturally using voice or text in **English**, **Telugu (తెలుగు)**, or **Hindi (हिंदी)** with native audio readout via Web Speech API.
2. **Conversational Clinical Extraction**: Powered by **Gemini 2.5 Flash** with strict Pydantic schemas to dynamically extract symptom severity, duration, patient age, and existing comorbidities.
3. **Hybrid Triage Engine**: Combines **deterministic clinical heuristics** (0–100 risk score based on duration escalation, age vulnerabilities, and red-flag symptom overrides) with an ensemble **Random Forest ML model** (trained on 132 symptom dimensions) providing calibrated differential diagnosis confidence percentages.
4. **Stratified Guidance**: Directs patients into four actionable triage tiers: `LOW` (self-care), `MODERATE` (teleconsultation/ASHA worker), `HIGH` (hospital visit within 24h), and `CRITICAL` (immediate emergency medical attention).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Client["Frontend Client (React 18 + TypeScript + Vite)"]
        UI["ChatTriage Intake UI"]
        STT["Web Speech API (Speech-to-Text: te-IN, hi-IN, en-US)"]
        TTS["SpeechSynthesis (Audio Question Guidance)"]
        Dashboard["SVG Risk Gauge & Clinical Recommendations"]
    end

    subgraph Server["API Gateway (FastAPI + Uvicorn)"]
        ChatRoute["POST /chat (Intake Stepper)"]
        AnalyzeRoute["POST /analyze (Hybrid Assessment)"]
        StaticRoute["Static SPA Mount (Serves React Build)"]
    end

    subgraph Intelligence["AI & Translation Services"]
        Translator["deep-translator (Bidirectional Regional Translation)"]
        Gemini["Google GenAI (gemini-2.5-flash with JSON Schemas)"]
    end

    subgraph HybridEngine["Hybrid Clinical Decision Engine"]
        RuleScorer["Dynamic Clinical Scorer (0-100 Risk)"]
        RFClassifier["Random Forest Classifier (132 Features -> 42 Diseases)"]
        Cache["Model & Rule Caching (.pkl)"]
    end

    UI <-->|Audio / Text| STT & TTS
    UI -->|POST /chat| ChatRoute
    UI -->|POST /analyze| AnalyzeRoute

    ChatRoute --> Translator
    ChatRoute --> Gemini
    AnalyzeRoute --> RuleScorer
    AnalyzeRoute --> RFClassifier
    RFClassifier <--> Cache
    AnalyzeRoute --> Translator
    StaticRoute --> UI
```

---

## 📐 Clinical Scoring & Risk Formulation

The triage algorithm ensures explainable, clinically sound risk scoring:

$$\text{Total Risk Score} = \min\left(100, \max\left(0, S_{\text{patient}} + \sum_{i=1}^{N} S_{\text{symptom}}^{(i)}\right)\right)$$

### 1. Patient Vulnerability ($S_{\text{patient}}$)
* **Age Vulnerability**: $\ge 60 \implies +12\text{ pts}$; $> 50 \implies +8\text{ pts}$.
* **Chronic Comorbidities**:
  * Heart Disease: $+25\text{ pts}$
  * COPD: $+20\text{ pts}$
  * Diabetes / Hypertension: $+15\text{ pts}$
  * Asthma: $+10\text{ pts}$

### 2. Symptom Contribution ($S_{\text{symptom}}$)
$$S_{\text{symptom}} = \left(B_{\text{sym}} \times M_{\text{sev}}\right) + D(\text{days}) + C_{\text{crit}}$$
* **Severity Multipliers**: Mild ($\times 1.0$), Moderate ($\times 1.5$), Severe ($\times 2.0$).
* **Duration Penalties**: $\ge 3\text{d} (+10)$, $\ge 7\text{d} (+15)$, $\ge 14\text{d} (+25)$, $\ge 30\text{d} (+40)$, $\ge 100\text{d} (+80\text{ chronic/critical})$.
* **Critical Overrides**: Immediate $+30\text{ pt}$ bonus for life-threatening symptoms (`chest_pain`, `breathlessness`, `bleeding`, `coma`, `paralysis`).

### 3. Triage Action Matrix
| Score Range | Triage Level | Prescribed Clinical Action |
| :--- | :--- | :--- |
| **0 – 25** | `LOW` | Hydration, rest, self-monitoring |
| **26 – 50** | `MODERATE` | Teleconsultation / contact local ASHA/ANM health worker |
| **51 – 75** | `HIGH` | Clinic or hospital visit within 24 hours |
| **76 – 100** | `CRITICAL` | Immediate emergency medical attention |

---

## 📊 Machine Learning Robustness & Noise Benchmark

To validate model resilience in noisy rural environments where patients omit symptoms, we tested under a **Symptom Dropout Stress Test**:

```
Total Records: 4,920 | Features: 132 | Disease Classes: 41
• Baseline 5-Fold Stratified CV: Top-1: 100.00% | Top-3: 100.00% | Top-5: 100.00%
• Dropping 1 symptom/patient:   Top-1:  99.98% | Top-3: 100.00% | Top-5: 100.00%
• Dropping 2 symptoms/patient:  Top-1:  98.82% | Top-3:  99.98% | Top-5:  99.98%
• Dropping 3 symptoms/patient:  Top-1:  94.61% | Top-3:  99.43% | Top-5: 100.00%
```

> **Clinical Insight**: Even when rural patients fail to mention 3 major symptoms, our Top-3 differential diagnostic accuracy remains at **99.43%**.

---

## 🚀 Quickstart & Installation

### Prerequisites
* Python 3.10+
* Node.js v18+ & npm

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/Jaswanth258/aadhya.git
cd aadhya

# Copy environment variables
cp .env.example backend/.env
```

### 2. Install Backend Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 3. Run Backend Test Suite
```bash
python -m pytest backend/test_main.py -v -o pythonpath=backend
```

### 4. Start the Application
```bash
# Start FastAPI Server (from backend directory)
uvicorn main:app --reload --port 8000
```

---

## 🛠️ Key API Endpoints

* **`POST /chat`**: Conversational intake stepper. Accepts chat history, user reply, and language code (`en`, `te`, `hi`). Returns the updated structured patient schema and the next conversational question.
* **`POST /analyze`**: Computes the final clinical assessment. Returns risk score, triage tier, detected symptoms, ML differential diagnosis percentages, and localized recommendations.
* **`GET /health`**: Healthcheck endpoint returning `{"status": "ok"}`.

---

## 📄 License
This project is licensed under the MIT License.

