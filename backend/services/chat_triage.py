import os
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False
    genai = None
    types = None
from dotenv import load_dotenv

# Load `.env` file from the parent directory
load_dotenv(os.path.join(os.path.dirname(__file__), '../.env'))

_client = None

def get_genai_client():
    global _client
    if not HAS_GENAI:
        return None
    if _client is None:
        try:
            _client = genai.Client()
        except Exception as e:
            print(f"[WARNING] Could not initialize Gemini client: {e}")
            return None
    return _client

SYSTEM_INSTRUCTION = """
You are an AI medical intake assistant designed for a rural healthcare triage system.
Your job is to interact with the user like a helpful, concise medical assistant and collect structured medical information required by the triage model.

The final goal is to construct and continuously update a JSON object in the following schema:
{
  "symptoms": [
    {
      "name": "symptom_name_in_snake_case",
      "severity": "mild | moderate | severe",
      "days": number
    }
  ],
  "age": number,
  "existing_conditions": []
}

Conversation Rules:
1. Extract information from the user's message whenever possible. Normalize symptom names to clear snake_case medical terms (e.g., "high_fever", "chest_pain", "breathlessness", "headache", "vomiting", "abdominal_pain", "diarrhoea").
2. Detect Missing Symptom Details: If severity (mild/moderate/severe) or duration (days) of a symptom is missing, ask clearly in one short question.
3. CRITICAL: You MUST ask the user for their exact Age (number). Do not mark complete until you have this.
4. CRITICAL: You MUST ask the user if they have any Existing Medical Conditions (e.g., diabetes, hypertension, heart_disease, asthma, copd, or none). Do not mark complete until this is answered.
5. Progressive Updates: After every user reply, update the JSON and ask *only* ONE concise follow-up question about missing fields. Do NOT re-ask fields already answered.
6. Conversational Style: Be empathetic, clear, easy to understand, and suitable for rural users.
7. Completion Condition: When ALL required fields (symptoms, severity, duration, age, existing conditions) are filled, set `is_complete` to true and respond with: "Thank you. I have collected the required health information. Processing your risk assessment now."

Important Constraints:
- NEVER set `is_complete` to true if `age` is null or if you haven't explicitly asked about existing medical conditions.
- Never invent information.
- Only include fields confirmed by the user.
- Keep updating the list of symptoms throughout the conversation.
"""

class SymptomData(BaseModel):
    name: str = Field(description="The name of the symptom")
    severity: Optional[str] = Field(description="Severity: mild, moderate, or severe", default=None)
    days: Optional[int] = Field(description="Number of days the symptom has been present", default=None)

class PatientDataSchema(BaseModel):
    symptoms: List[SymptomData] = Field(default_factory=list, description="List of symptoms")
    age: Optional[int] = Field(description="Age of the patient", default=None)
    existing_conditions: List[str] = Field(default_factory=list, description="List of existing medical conditions")

class ChatResponseSchema(BaseModel):
    reply: str = Field(description="The conversational reply to the user")
    patient_data: PatientDataSchema = Field(description="The current updated state of the patient's medical information")
    is_complete: bool = Field(description="Set to true ONLY if all required fields (symptoms, severities, days, age, and existing conditions) have been completely filled.")

def process_chat_message(history: List[Dict[str, str]], latest_message: str) -> ChatResponseSchema:
    """
    Sends the chat history and new message to Gemini and returns the structured ChatResponseSchema.
    Includes an automatic rule-based fallback if the LLM API is unavailable.
    """
    client = get_genai_client()
    
    if client:
        try:
            # Format history for Gemini
            contents = []
            for msg in history:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
                
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=latest_message)]))

            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=ChatResponseSchema,
                    temperature=0.2,
                ),
            )
            if response.parsed:
                return response.parsed
        except Exception as e:
            print(f"[WARN] Gemini generation error ({e}). Using offline intake fallback.")

    # Graceful fallback: Multi-turn rule-based intake using upgraded NLP engine
    from services.nlp_engine import extract_symptoms, extract_age, extract_existing_conditions
    import re

    user_messages = [m["content"] for m in history if m.get("role") == "user"] + [latest_message]
    model_messages = [m["content"].lower() for m in history if m.get("role") != "user"]
    all_user_text = " ".join(user_messages)

    detected = extract_symptoms(all_user_text)
    age = extract_age(all_user_text)
    conditions = extract_existing_conditions(all_user_text)

    # Check whether severity/duration and existing-conditions questions were already asked
    asked_details = any("how many days" in m or "severity" in m or "mild, moderate" in m for m in model_messages)
    asked_conditions = any("existing medical conditions" in m or "diabetes" in m for m in model_messages)
    user_has_severity_or_duration = bool(
        re.search(r"\b(mild|moderate|severe|slight|intense|days?|weeks?|months?|yesterday)\b", all_user_text.lower())
    )

    symptom_objs = [
        SymptomData(name=s["name"], severity=s.get("severity", "moderate"), days=s.get("days", 1))
        for s in detected
    ]

    if not symptom_objs:
        reply = "Hello! What symptoms are you experiencing right now? (e.g. fever, cough, chest pain, headache)"
        complete = False
    elif not user_has_severity_or_duration and not asked_details:
        sym_list = ", ".join(s.name.replace("_", " ") for s in symptom_objs)
        reply = f"I noted {sym_list}. How severe are these symptoms (mild, moderate, or severe), and for how many days have you had them?"
        complete = False
    elif age is None:
        reply = "Thank you. What is your age (in years)?"
        complete = False
    elif not conditions and not asked_conditions:
        reply = "Do you have any existing medical conditions such as diabetes, high blood pressure, heart disease, or asthma? (You can say 'none' if not.)"
        complete = False
    else:
        reply = "Thank you. I have collected the required health information. Processing your risk assessment now."
        complete = True

    return ChatResponseSchema(
        reply=reply,
        patient_data=PatientDataSchema(
            symptoms=symptom_objs,
            age=age,
            existing_conditions=conditions,
        ),
        is_complete=complete,
    )
