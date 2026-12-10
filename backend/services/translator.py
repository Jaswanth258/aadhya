try:
    from deep_translator import GoogleTranslator
    HAS_DEEP_TRANSLATOR = True
except ImportError:
    HAS_DEEP_TRANSLATOR = False

def translate_text(text: str, src: str = 'te', dest: str = 'en') -> str:
    if not HAS_DEEP_TRANSLATOR or not text or src == dest:
        return text
    try:
        translated = GoogleTranslator(source=src, target=dest).translate(text)
        return translated or text
    except Exception as e:
        print(f"Translation error: {e}")
        return text  # Fallback to original text if fails

