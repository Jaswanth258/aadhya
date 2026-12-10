import { useState, useRef, useEffect, useCallback } from 'react';
import { Mic, MicOff, ArrowRight, Activity, Heart, Thermometer, Wind, HelpCircle, Volume2, VolumeX, RotateCcw } from 'lucide-react';
import type { Lang } from '../App';

const STRINGS: Record<Lang, {
    title: string; placeholder: string; send: string;
    listening: string; online: string; speakAlt: string; stopAlt: string;
    autoVoiceOn: string; autoVoiceOff: string; handsFreeOn: string; handsFreeOff: string;
    reset: string; initialQ: string;
}> = {
    en: {
        title: 'Health Assessment',
        placeholder: 'Type or speak your answer...',
        send: 'Continue',
        listening: 'Listening continuously... (pause to send)',
        online: '● Active',
        speakAlt: 'Replay question',
        stopAlt: 'Stop speaking',
        autoVoiceOn: 'Voice: ON',
        autoVoiceOff: 'Voice: Muted',
        handsFreeOn: 'Hands-Free',
        handsFreeOff: 'Tap Mic',
        reset: 'Restart',
        initialQ: 'Hello! What symptoms are you experiencing right now? (e.g. fever, cough, headache)',
    },
    te: {
        title: 'ఆరోగ్య మూల్యాంకనం',
        placeholder: 'మీ సమాధానం టైప్ చేయండి లేదా మాట్లాడండి...',
        send: 'కొనసాగించు',
        listening: 'నిరంతరం వింటున్నాను... (పంపడానికి ఆగండి)',
        online: '● క్రియాశీలం',
        speakAlt: 'ప్రశ్న చదవండి',
        stopAlt: 'ఆపండి',
        autoVoiceOn: 'వాయిస్: ON',
        autoVoiceOff: 'వాయిస్: మ్యూట్',
        handsFreeOn: 'హ్యాండ్స్-ఫ్రీ',
        handsFreeOff: 'మైక్ నొక్కండి',
        reset: 'మళ్ళీ ప్రారంభించు',
        initialQ: 'నమస్కారం! మీకు ఏ లక్షణాలు ఉన్నాయో చెప్పండి — ఉదాహరణకు జ్వరం, దగ్గు, తలనొప్పి వంటివి.',
    },
    hi: {
        title: 'स्वास्थ्य मूल्यांकन',
        placeholder: 'अपना उत्तर टाइप करें या बोलें...',
        send: 'जारी रखें',
        listening: 'लगातार सुन रहा हूँ... (भेजने के लिए रुकें)',
        online: '● सक्रिय',
        speakAlt: 'प्रश्न सुनें',
        stopAlt: 'रोकें',
        autoVoiceOn: 'आवाज़: ON',
        autoVoiceOff: 'आवाज़: म्यूट',
        handsFreeOn: 'हैंड्स-फ्री',
        handsFreeOff: 'माइक दबाएं',
        reset: 'पुनः आरंभ',
        initialQ: 'नमस्ते! अभी आप कौन से लक्षण महसूस कर रहे हैं? (जैसे बुखार, खांसी, सिरदर्द)',
    },
};

const VOICE_LANG: Record<Lang, string> = {
    en: 'en-US',
    te: 'te-IN',
    hi: 'hi-IN',
};

function getQuestionIcon(text: string) {
    const lower = text.toLowerCase();
    if (lower.includes('fever') || lower.includes('जुखाम') || lower.includes('बुखार') || lower.includes('జ్వరం') || lower.includes('pain'))
        return <Thermometer size={28} />;
    if (lower.includes('breath') || lower.includes('cough') || lower.includes('सांस') || lower.includes('खांसी') || lower.includes('శ్వాస'))
        return <Wind size={28} />;
    if (lower.includes('age') || lower.includes('वय') || lower.includes('उम्र') || lower.includes('condition') || lower.includes('diabetes'))
        return <Heart size={28} />;
    if (lower.includes('symptom') || lower.includes('लक్షణ') || lower.includes('लक्षण'))
        return <Activity size={28} />;
    return <HelpCircle size={28} />;
}

interface PatientData {
    symptoms: Array<{ name: string; severity?: string; days?: number }>;
    age?: number;
    existing_conditions: string[];
}

interface ChatTriageProps {
    onAssessmentReady: (data: PatientData) => void;
    onReset?: () => void;
    language: Lang;
}

interface QA { question: string; answer: string; }

export function ChatTriage({ onAssessmentReady, onReset, language }: ChatTriageProps) {
    const t = STRINGS[language];

    const [currentQuestion, setCurrentQuestion] = useState<string>(t.initialQ);
    const [history, setHistory] = useState<{ role: string; content: string }[]>([]);
    const [qaPairs, setQAPairs] = useState<QA[]>([]);
    const [input, setInput] = useState('');
    const [isTyping, setIsTyping] = useState(false);
    const [isListening, setIsListening] = useState(false);
    const [isSpeaking, setIsSpeaking] = useState(false);
    const [autoVoice, setAutoVoice] = useState(true);       // Speak AI replies automatically by default
    const [handsFree, setHandsFree] = useState(false);      // Continuous listen -> auto-send -> AI speaks -> listen again
    const [isComplete, setIsComplete] = useState(false);
    const [slideKey, setSlideKey] = useState(0);

    const inputRef = useRef<HTMLInputElement>(null);
    const recognitionRef = useRef<any>(null);
    const silenceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const transcriptBufferRef = useRef<string>('');
    const handsFreeRef = useRef<boolean>(false);
    const isCompleteRef = useRef<boolean>(false);

    useEffect(() => { handsFreeRef.current = handsFree; }, [handsFree]);
    useEffect(() => { isCompleteRef.current = isComplete; }, [isComplete]);

    const stopListening = useCallback(() => {
        if (silenceTimerRef.current) {
            clearTimeout(silenceTimerRef.current);
            silenceTimerRef.current = null;
        }
        if (recognitionRef.current) {
            try {
                recognitionRef.current.onend = null;
                recognitionRef.current.stop();
            } catch { /* ignore */ }
            recognitionRef.current = null;
        }
        setIsListening(false);
    }, []);

    // Cleanup on unmount
    useEffect(() => {
        return () => {
            stopListening();
            window.speechSynthesis?.cancel();
        };
    }, [stopListening]);

    useEffect(() => {
        setTimeout(() => inputRef.current?.focus(), 300);
    }, [currentQuestion]);

    useEffect(() => {
        if (qaPairs.length === 0) {
            setCurrentQuestion(STRINGS[language].initialQ);
        }
    }, [language, qaPairs.length]);

    // ── Core Send Function (used by both manual click & voice auto-send) ──
    const submitMessage = useCallback(async (rawText: string) => {
        const trimmed = rawText.trim();
        if (!trimmed || isTyping) return;

        stopListening();
        window.speechSynthesis?.cancel();
        setIsSpeaking(false);

        const newQA: QA = { question: currentQuestion, answer: trimmed };
        setQAPairs(prev => [...prev, newQA]);
        setInput('');
        transcriptBufferRef.current = '';
        setIsTyping(true);

        const updatedHistory = [
            ...history,
            { role: 'model', content: currentQuestion },
            { role: 'user', content: trimmed },
        ];
        setHistory(updatedHistory);

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    history: updatedHistory,
                    message: trimmed,
                    language,
                })
            });

            if (!response.ok) throw new Error('Failed');
            const data = await response.json();

            setSlideKey(k => k + 1);
            setCurrentQuestion(data.reply);

            if (data.is_complete) {
                setIsComplete(true);
                setHandsFree(false);
                setTimeout(() => onAssessmentReady(data.patient_data), 1400);
            }
        } catch {
            setCurrentQuestion(
                language === 'hi' ? 'क्षमा करें, कनेक्शन समस्या। कृपया पुनः प्रयास करें।'
                    : language === 'te' ? 'క్షమించండి, సంప్రదింపు సమస్య. తిరిగి ప్రయత్నించండి.'
                        : 'Sorry, there was a connection issue. Please try again.'
            );
            setSlideKey(k => k + 1);
        } finally {
            setIsTyping(false);
        }
    }, [currentQuestion, history, isTyping, language, onAssessmentReady, stopListening]);

    const submitRef = useRef(submitMessage);
    useEffect(() => { submitRef.current = submitMessage; }, [submitMessage]);

    // ── Continuous Voice Input (Mic) ──
    const startListening = useCallback(() => {
        // @ts-ignore
        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR) {
            alert("Your browser doesn't support Speech Recognition. Please use Chrome or Edge.");
            return;
        }

        stopListening();
        window.speechSynthesis?.cancel();
        setIsSpeaking(false);

        const recognition = new SR();
        recognition.lang = VOICE_LANG[language];
        recognition.continuous = true;
        recognition.interimResults = true;
        transcriptBufferRef.current = '';

        recognition.onstart = () => setIsListening(true);

        recognition.onresult = (e: any) => {
            let finalPart = '';
            let interimPart = '';
            for (let i = 0; i < e.results.length; i++) {
                const res = e.results[i];
                if (res.isFinal) {
                    finalPart += res[0].transcript + ' ';
                } else {
                    interimPart += res[0].transcript;
                }
            }
            const combined = (finalPart + interimPart).trim();
            transcriptBufferRef.current = combined;
            setInput(combined);

            // Auto-send after 1.6s of silence once we have spoken words
            if (silenceTimerRef.current) clearTimeout(silenceTimerRef.current);
            if (combined.length > 0) {
                silenceTimerRef.current = setTimeout(() => {
                    const toSend = transcriptBufferRef.current.trim();
                    if (toSend) {
                        submitRef.current(toSend);
                    }
                }, 1600);
            }
        };

        recognition.onerror = (e: any) => {
            if (e.error === 'no-speech' && handsFreeRef.current && !isCompleteRef.current) {
                return; // let onend restart if hands-free
            }
            stopListening();
        };

        recognition.onend = () => {
            setIsListening(false);
            recognitionRef.current = null;
        };

        recognitionRef.current = recognition;
        try {
            recognition.start();
        } catch {
            stopListening();
        }
    }, [language, stopListening]);

    // ── TTS Speaker (used for both auto-speak & manual replay) ──
    const speakText = useCallback((textToSpeak: string, resumeMicAfter: boolean) => {
        const synth = window.speechSynthesis;
        if (!synth || !textToSpeak) return;

        const runSpeak = (voiceList: SpeechSynthesisVoice[]) => {
            const utterance = new SpeechSynthesisUtterance(textToSpeak);
            utterance.lang = VOICE_LANG[language];
            utterance.rate = 0.95;
            utterance.pitch = 1.0;
            utterance.volume = 1.0;

            const langPrefix = VOICE_LANG[language].split('-')[0];
            const exactMatch = voiceList.find(v => v.lang === VOICE_LANG[language]);
            const prefixMatch = voiceList.find(v => v.lang.startsWith(langPrefix));
            utterance.voice = exactMatch || prefixMatch || null;

            utterance.onend = () => {
                setIsSpeaking(false);
                if (resumeMicAfter && handsFreeRef.current && !isCompleteRef.current) {
                    startListening();
                }
            };
            utterance.onerror = () => setIsSpeaking(false);

            setIsSpeaking(true);
            synth.cancel();
            synth.speak(utterance);
        };

        const voices = synth.getVoices();
        if (voices.length > 0) {
            runSpeak(voices);
        } else {
            synth.onvoiceschanged = () => {
                runSpeak(synth.getVoices());
                synth.onvoiceschanged = null;
            };
        }
    }, [language, startListening]);

    // Auto-speak whenever a new AI question arrives (if autoVoice is ON)
    useEffect(() => {
        if (!autoVoice || isTyping) {
            return;
        }
        // Small delay lets React commit UI before speaking
        const timer = setTimeout(() => {
            speakText(currentQuestion, handsFreeRef.current);
        }, 120);
        return () => clearTimeout(timer);
    }, [currentQuestion, autoVoice, isTyping, speakText]);

    const handleManualSpeakToggle = () => {
        const synth = window.speechSynthesis;
        if (!synth) {
            alert('Your browser does not support Text-to-Speech.');
            return;
        }
        if (isSpeaking) {
            synth.cancel();
            setIsSpeaking(false);
        } else {
            speakText(currentQuestion, false);
        }
    };

    const handleMicClick = () => {
        if (isListening) {
            setHandsFree(false);
            stopListening();
        } else {
            setHandsFree(true);
            startListening();
        }
    };

    const handleResetChat = () => {
        stopListening();
        window.speechSynthesis?.cancel();
        setIsSpeaking(false);
        setHandsFree(false);
        setIsComplete(false);
        setHistory([]);
        setQAPairs([]);
        setInput('');
        setCurrentQuestion(STRINGS[language].initialQ);
        setSlideKey(k => k + 1);
        onReset?.();
    };

    const progressCount = Math.min(qaPairs.length, 6);

    return (
        <div className="intake-wizard glass-panel fade-in">

            {/* ── Header Strip ── */}
            <div className="wizard-header" style={{ flexWrap: 'wrap', gap: '10px' }}>
                <div className="wizard-brand">
                    <span className="wizard-brand-dot"></span>
                    <span className="wizard-brand-name">{t.title}</span>
                    <span className="wizard-status">{t.online}</span>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                    {/* Auto-Voice Toggle */}
                    <button
                        type="button"
                        onClick={() => {
                            const next = !autoVoice;
                            setAutoVoice(next);
                            if (!next) {
                                window.speechSynthesis?.cancel();
                                setIsSpeaking(false);
                            }
                        }}
                        className={`lang-btn ${autoVoice ? 'active' : ''}`}
                        style={{ padding: '4px 10px', fontSize: '0.75rem', display: 'inline-flex', alignItems: 'center', gap: '5px' }}
                        title="Toggle automatic AI voice readout"
                    >
                        {autoVoice ? <Volume2 size={14} /> : <VolumeX size={14} />}
                        {autoVoice ? t.autoVoiceOn : t.autoVoiceOff}
                    </button>

                    {/* Hands-Free Continuous Voice Toggle */}
                    <button
                        type="button"
                        onClick={handleMicClick}
                        disabled={isTyping || isComplete}
                        className={`lang-btn ${handsFree || isListening ? 'active' : ''}`}
                        style={{
                            padding: '4px 10px',
                            fontSize: '0.75rem',
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '5px',
                            borderColor: isListening ? 'rgba(239,68,68,0.6)' : undefined,
                            color: isListening ? '#fca5a5' : undefined,
                        }}
                        title="Toggle continuous hands-free voice conversation"
                    >
                        {isListening ? <MicOff size={14} /> : <Mic size={14} />}
                        {handsFree || isListening ? t.handsFreeOn : t.handsFreeOff}
                    </button>

                    {/* Restart Assessment */}
                    {qaPairs.length > 0 && (
                        <button
                            type="button"
                            onClick={handleResetChat}
                            className="lang-btn"
                            style={{ padding: '4px 10px', fontSize: '0.75rem', display: 'inline-flex', alignItems: 'center', gap: '5px' }}
                            title="Start a new assessment"
                        >
                            <RotateCcw size={13} />
                            {t.reset}
                        </button>
                    )}

                    <div className="wizard-progress-dots" style={{ marginLeft: '4px' }}>
                        {Array.from({ length: 6 }).map((_, i) => (
                            <span
                                key={i}
                                className={`progress-dot ${i < progressCount ? 'filled' : ''} ${i === progressCount ? 'current anim' : ''}`}
                            />
                        ))}
                    </div>
                </div>
            </div>

            {/* ── Body ── */}
            <div className="wizard-body">

                {/* Animated Icon */}
                <div className="question-icon-ring" key={`icon-${slideKey}`}>
                    {getQuestionIcon(currentQuestion)}
                </div>

                {/* Question Card + Speaker */}
                <div style={{ width: '100%', maxWidth: '640px', position: 'relative' }}>
                    <div className="question-card" key={`q-${slideKey}`}>
                        {isTyping
                            ? <span className="typing-skeleton">
                                {[0, 0.15, 0.3].map((d, i) => (
                                    <span key={i} className="typing-dot" style={{ animationDelay: `${d}s` }} />
                                ))}
                            </span>
                            : <p className="question-text">{currentQuestion}</p>
                        }
                    </div>

                    {/* Speaker button — top right of question card */}
                    {!isTyping && (
                        <button
                            type="button"
                            onClick={handleManualSpeakToggle}
                            className={`tts-btn ${isSpeaking ? 'speaking' : ''}`}
                            title={isSpeaking ? t.stopAlt : t.speakAlt}
                        >
                            {isSpeaking ? <VolumeX size={15} /> : <Volume2 size={15} />}
                        </button>
                    )}
                </div>

                {/* Q&A History Chips */}
                {qaPairs.length > 0 && (
                    <div className="qa-history">
                        {qaPairs.slice(-2).map((qa, i) => (
                            <div key={i} className="qa-chip">
                                <span className="qa-chip-q">
                                    {qa.question.slice(0, 42)}{qa.question.length > 42 ? '…' : ''}
                                </span>
                                <span className="qa-chip-a">
                                    ✓ {qa.answer.slice(0, 48)}{qa.answer.length > 48 ? '…' : ''}
                                </span>
                            </div>
                        ))}
                    </div>
                )}
            </div>

            {/* ── Input Panel ── */}
            <div className="wizard-input-panel">
                <div className={`wizard-input-wrap ${isListening ? 'listening' : ''}`}>
                    <input
                        ref={inputRef}
                        type="text"
                        value={input}
                        onChange={e => setInput(e.target.value)}
                        onKeyDown={e => e.key === 'Enter' && submitMessage(input)}
                        placeholder={isListening ? t.listening : t.placeholder}
                        disabled={isTyping || isComplete}
                        className="wizard-input"
                    />
                    <button
                        type="button"
                        onClick={handleMicClick}
                        className={`wizard-mic-btn ${isListening ? 'active' : ''}`}
                        disabled={isTyping || isComplete}
                        title={isListening ? 'Stop listening' : 'Speak continuously (auto-sends on pause)'}
                    >
                        {isListening ? <MicOff size={17} /> : <Mic size={17} />}
                    </button>
                </div>
                <button
                    type="button"
                    onClick={() => submitMessage(input)}
                    disabled={isTyping || isComplete || !input.trim()}
                    className="wizard-send-btn"
                >
                    {isTyping
                        ? <span className="btn-spinner" />
                        : <>{t.send} <ArrowRight size={17} style={{ marginLeft: 6 }} /></>
                    }
                </button>
            </div>
        </div>
    );
}
