"""
main.py - Mental Health Voice Agent (Vosk ASR, Ollama optional, Murf Falcon TTS, pyttsx3 fallback)

Place this file in your project folder alongside:
- vosk-model-small-en-us-0.15/   (download & unzip the Vosk model)
Environment:
- Optional: set MURF_API_KEY as an environment variable (recommended)
    Windows PowerShell (temporary): $env:MURF_API_KEY="your_key"
    macOS/Linux: export MURF_API_KEY="your_key"
- Optional: install Ollama & pull llama3 for better responses:
    ollama pull llama3
"""

import os
import sys
import json
import time
import subprocess
import requests

import sounddevice as sd
import soundfile as sf
from vosk import Model, KaldiRecognizer
import pyttsx3

# --------------------------
# CONFIG
# --------------------------
ASR_MODEL_PATH = "vosk-model-small-en-us-0.15"   # adjust if you put it elsewhere
RECORD_SECONDS = 6
SAMPLE_RATE = 16000

MURF_API_KEY = os.getenv("MURF_API_KEY", "ap2_01ce618e-b088-496c-94f5-7dcda551e352")    # set this in environment (recommended)
MURF_TTS_URL = "https://api.murf.ai/v1/speech/generate"

# initialize fallback TTS (pyttsx3)
_fallback_tts = pyttsx3.init()
_fallback_tts.setProperty("rate", 160)

# --------------------------
# Recording helper
# --------------------------
def record_audio(filename="input.wav", duration=RECORD_SECONDS, fs=SAMPLE_RATE):
    print(f"\n Recording {duration} seconds... Speak now!")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    sf.write(filename, recording, fs)
    print("Recorded:", filename)
    return filename

# --------------------------
# Vosk transcription (verbose & safe)
# --------------------------
def transcribe_vosk(wavfile):
    print("\nTranscribing (Vosk offline)...")
    if not os.path.exists(ASR_MODEL_PATH):
        raise FileNotFoundError(f"Vosk model folder not found at '{ASR_MODEL_PATH}'. Please download & unzip the model.")
    # quick check to ensure model files exist (avoid nested-folder problem)
    top_entries = os.listdir(ASR_MODEL_PATH)
    if len(top_entries) == 1 and top_entries[0].startswith("vosk-model-"):
        # likely nested; point user out
        raise FileNotFoundError(f"Model folder appears nested. Top entry: {top_entries[0]}. Flatten the folder so files like 'am', 'conf' are at top level of '{ASR_MODEL_PATH}'.")
    try:
        model = Model(ASR_MODEL_PATH)
    except Exception as e:
        print("ERROR creating Vosk Model():", e)
        raise

    rec = KaldiRecognizer(model, SAMPLE_RATE)

    data, sr = sf.read(wavfile, dtype='int16')
    if data.ndim > 1:
        data = data[:, 0]

    rec.AcceptWaveform(data.tobytes())
    result = rec.Result()
    try:
        text = json.loads(result).get("text", "")
    except Exception:
        text = ""
    print("You said:", repr(text))
    return text

# --------------------------
# Ollama LLM (optional)
# --------------------------
def ask_ollama(prompt_text, timeout=25):
    """
    Attempts to call local Ollama llama3. If ollama not available or fails, returns None.
    """
    try:
        proc = subprocess.Popen(
            ["ollama", "run", "llama3"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        out, err = proc.communicate(prompt_text, timeout=timeout)
        if proc.returncode == 0:
            return out.strip()
    except FileNotFoundError:
        # Ollama CLI not installed
        return None
    except subprocess.TimeoutExpired:
        proc.kill()
        return None
    except Exception as e:
        print("Ollama call error:", e)
        return None
    return None

# --------------------------
# Fallback rule-based responder
# --------------------------
def fallback_mental_health_reply(text):
    t = text.lower()
    sadness = ["sad", "depressed", "down", "hopeless", "unmotivated", "lonely"]
    anxiety = ["anxious", "anxiety", "nervous", "panic", "worried", "stressed"]
    anger = ["angry", "mad", "frustrat"]
    tired = ["tired", "exhausted", "sleep", "burnout"]

    if any(w in t for w in sadness):
        reply = ("I'm really sorry you're feeling this way. A slow breathing exercise can help — "
                 "breathe in for 4 seconds, hold 4, and exhale for 6. Would you like to try that now? ")
    elif any(w in t for w in anxiety):
        reply = ("I hear you — anxiety can feel overwhelming. Try grounding: name 5 things you can see, 4 you can touch. "
                 "Would you like a short guided breathing exercise?")
    elif any(w in t for w in anger):
        reply = ("It sounds like you're frustrated. It's okay to step away for a moment — try taking three slow breaths. "
                 "Would you like a quick grounding tip?")
    elif any(w in t for w in tired):
        reply = ("You sound tired. Small things like hydration, a short walk, or a 20-minute nap might help. "
                 "Would you like a relaxation suggestion?")
    else:
        reply = ("Thanks for sharing. I'm here to listen. How would you describe your feelings in one sentence?")

    # Always include safety reminder
    reply += " If you ever feel like you might harm yourself or others, please contact local emergency services or a trusted person right away."
    return reply

# --------------------------
# Build Ollama prompt
# --------------------------
def build_prompt(user_text):
    return f"""
You are a compassionate, supportive mental health check-in assistant.
- Keep replies short (2-4 sentences).
- Use empathy, avoid medical advice.
- Offer 1 simple coping exercise (breathing, grounding, tiny activity).
- End with a question to keep the conversation going.
- Always include a safety instruction: "If you feel in danger, contact local emergency services or a trusted person."

User says: "{user_text}"
"""

# --------------------------
# Murf Falcon TTS (robust) - uses header "api-key"
# --------------------------
def _fallback_speak(text):
    print("\n(Fallback) Speaking with pyttsx3:")
    print(text)
    _fallback_tts.say(text)
    _fallback_tts.runAndWait()

def murf_speak(text, voice_id="en-US-ryan", fmt="MP3", max_retries=2):
    """
    Generate speech via Murf Falcon TTS (requires MURF_API_KEY env var or set above).
    Falls back to pyttsx3 if Murf fails or key missing.
    """
    key = MURF_API_KEY
    if not key:
        print("Murf API key not set. Using fallback TTS.")
        _fallback_speak(text)
        return

    payload = {
        "voiceId": voice_id,
        "text": text,
        "format": fmt
    }

    headers = {
        "api-key": key,                 # required header name
        "Content-Type": "application/json"
    }

    for attempt in range(1, max_retries + 1):
        try:
            print(f"\n Generating Murf Falcon speech (attempt {attempt})...")
            res = requests.post(MURF_TTS_URL, json=payload, headers=headers, timeout=30)
        except Exception as e:
            print("Network/requests error:", e)
            if attempt == max_retries:
                print(" All Murf attempts failed — using fallback TTS.")
                _fallback_speak(text)
                return
            time.sleep(1)
            continue

        if res.status_code == 200:
            try:
                data = res.json()
                audio_url = data.get("audioFile") or data.get("audio_url") or data.get("audio_url_mp3")
                if not audio_url:
                    print("Murf response JSON missing audio URL:", data)
                    _fallback_speak(text)
                    return

                # download and play
                audio_bytes = requests.get(audio_url, timeout=30).content
                with open("response_murf.mp3", "wb") as f:
                    f.write(audio_bytes)

                # play audio (soundfile expects WAV/FLAC/other; mp3 support may vary)
                # soundfile may not read mp3 depending on system. Try using sounddevice + sf.read.
                try:
                    data_arr, fs = sf.read("response_murf.mp3")
                    sd.play(data_arr, fs)
                    sd.wait()
                except Exception as e:
                    # fallback: use pyttsx3 if mp3 can't be read/played
                    print(" Could not play MP3 via soundfile:", e)
                    _fallback_speak(text)
                return

            except Exception as e:
                print(" Error handling Murf response:", e)
                print("Response text:", res.text[:1000])
                _fallback_speak(text)
                return
        else:
            print(f" Murf returned HTTP {res.status_code}: {res.text}")
            if res.status_code in (400, 401, 403):
                print(" Auth/Bad Request. Check your MURF_API_KEY and header 'api-key'.")
                _fallback_speak(text)
                return
            if attempt == max_retries:
                print(" All Murf attempts failed — using fallback TTS.")
                _fallback_speak(text)
                return
            time.sleep(1)

# --------------------------
# Main flow
# --------------------------
def main():
    print("\n=== MENTAL HEALTH VOICE AGENT (MURF FALCON) ===\n")
    print("Tip: Keep your message short (6 seconds will be recorded).")

    wav = record_audio()
    try:
        user_text = transcribe_vosk(wav)
    except FileNotFoundError as fe:
        print("ERROR:", fe)
        print("Please fix the model folder and run again.")
        return
    except Exception as e:
        print("Unexpected Vosk error:", e)
        return

    if not user_text.strip():
        murf_speak("Sorry, I couldn't understand. Could you please say that again in one short sentence?")
        return

    # Use Ollama if available, otherwise fallback
    prompt = build_prompt(user_text)
    ollama_reply = ask_ollama(prompt)
    if ollama_reply:
        reply = ollama_reply
    else:
        print(" Ollama not found or failed — using fallback responder.")
        reply = fallback_mental_health_reply(user_text)

    print("\n AI reply (text):", reply)
    murf_speak(reply)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as e:
        print("Fatal error:", e)
        sys.exit(1)
