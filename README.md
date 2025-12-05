A Murf Falcon Powered Voice Agent for Emotional Check-ins

The Mental Health Voice Companion is an empathetic, voice-based emotional check-in assistant.
It listens to how a user feels, interprets their emotional state, and responds with a supportive, human-sounding voice generated using Murf Falcon TTS.

The project uses:

Vosk (Offline ASR) for Speech-to-Text

Ollama Llama3 (Local LLM) for natural, context-aware responses (auto-fallback to rule-based engine if unavailable)

Murf Falcon for natural, expressive Text-to-Speech output

This project is built for the Murf Voice Agent Hackathon and satisfies all Round-1 requirements.

System Architecture:

User → Microphone → Vosk ASR → (Ollama Llama3 or Fallback Logic)
                         ↓
                     Murf Falcon TTS → Audio Output

Repository Structre:

voice_mental_agent/
│── main.py
│── README.md
│── vosk-model-small-en-us-0.15/   # Download separately
