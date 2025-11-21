import streamlit as st
import requests
import time
from streamlit_mic_recorder import mic_recorder
from pydub import AudioSegment
import io

API_URL = "http://localhost:8000"  # Change if backend is hosted remotely

st.set_page_config(page_title="PDF Voice & Text Assistant", layout="wide")
st.title("📚 PDF Voice & Text Assistant")

# Session states
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "speak_answers" not in st.session_state:
    st.session_state.speak_answers = True  # default ON for demo

# === PDF Upload ===
with st.expander("📄 Upload PDF", expanded=True):
    uploaded_pdf = st.file_uploader("Upload your PDF", type="pdf")
    if st.button("Upload and Process PDF") and uploaded_pdf:
        with st.spinner("Processing PDF..."):
            res = requests.post(
                f"{API_URL}/upload-pdf",
                files={"file": (uploaded_pdf.name, uploaded_pdf, "application/pdf")}
            )
        msg_placeholder = st.empty()
        if res.status_code == 200:
            msg_placeholder.success("✅ PDF processed successfully!")
            time.sleep(1)
            st.rerun()
        else:
            try:
                detail = res.json().get("detail", "Unknown error")
            except Exception:
                detail = res.text
            msg_placeholder.error(f"❌ Error: {detail}")
        time.sleep(1)
        st.rerun()

st.divider()

# === Controls ===
colc1, colc2 = st.columns([1, 1])
with colc1:
    st.toggle("🔊 Speak answers (ElevenLabs)", key="speak_answers", value=st.session_state.speak_answers,
              help="Return audio answers (MP3) using ElevenLabs")
with colc2:
    st.caption("Tip: Use the microphone widget or upload an audio file below.")

# === Helper functions ===
def play_audio(audio_path):
    """Append a timestamp to audio URL to avoid 304 caching."""
    unique_url = f"{API_URL}{audio_path}?t={int(time.time())}"
    st.audio(unique_url, format="audio/mp3")
    st.markdown(f"[⬇️ Download answer audio]({unique_url})")


def webm_to_wav_bytes(webm_bytes):
    """Convert WebM audio bytes to WAV bytes."""
    audio = AudioSegment.from_file(io.BytesIO(webm_bytes), format="webm")
    wav_io = io.BytesIO()
    audio.export(wav_io, format="wav")
    wav_io.seek(0)
    return wav_io

# === Chat Input (Text) ===
user_input = st.text_input("Ask something by typing...", key="text_input")

if st.button("Send", key="send_button") and user_input:
    if st.session_state.speak_answers:
        with st.spinner("Thinking..."):
            res = requests.get(f"{API_URL}/chat", params={"question": user_input})
        if res.status_code == 200:
            data = res.json()
            st.session_state.chat_history.append(("You", user_input))
            st.session_state.chat_history.append(("Bot", data["answer"]))

            # TTS
            with st.spinner("🔊 Generating audio..."):
                tts_res = requests.post(f"{API_URL}/tts", json={"text": data["answer"]})
            if tts_res.status_code == 200:
                audio_url = tts_res.json().get("audio_url")
                if audio_url:
                    play_audio(audio_url)
            else:
                st.error("TTS failed.")
        else:
            try:
                detail = res.json().get("detail", "Unknown error")
            except Exception:
                detail = res.text
            st.error("❌ Chat failed: " + detail)

        st.session_state.pop("text_input")
        st.rerun()
    else:
        with st.spinner("Thinking..."):
            res = requests.get(f"{API_URL}/chat", params={"question": user_input})
        if res.status_code == 200:
            data = res.json()
            st.session_state.chat_history.append(("You", user_input))
            st.session_state.chat_history.append(("Bot", data["answer"]))
            st.session_state.pop("text_input")
            st.rerun()
        else:
            try:
                detail = res.json().get("detail", "Unknown error")
            except Exception:
                detail = res.text
            st.error("❌ Chat failed: " + detail)

# === Voice Control (Mic) ===
st.subheader("🎙️ Voice Question")

audio_data = mic_recorder(start_prompt="Start recording", stop_prompt="Stop recording")

if audio_data:
    # Convert WebM to WAV before sending
    wav_io = webm_to_wav_bytes(audio_data['bytes'])

    with st.spinner("🧠 Transcribing and answering..."):
        endpoint = "/voice-chat-audio" if st.session_state.speak_answers else "/voice-chat"
        response = requests.post(
            f"{API_URL}{endpoint}",
            files={"audio": ("audio.wav", wav_io, "audio/wav")}
        )

    if response.status_code == 200:
        data = response.json()
        st.session_state.chat_history.append(("You (voice)", data.get("transcribed", "")))
        st.session_state.chat_history.append(("Bot", data.get("answer", "")))

        audio_url = data.get("audio_url")
        if audio_url:
            play_audio(audio_url)
        st.rerun()
    else:
        try:
            detail = response.json().get("detail", "Unknown error")
        except Exception:
            detail = response.text
        st.error("❌ Voice processing failed: " + detail)

# === Upload Audio Question (file) ===
with st.expander("🎧 Upload audio question", expanded=False):
    audio_file_uploader = st.file_uploader("Upload an audio question (wav/mp3/m4a)", type=["wav", "mp3", "m4a"])
    if st.button("Ask via uploaded audio") and audio_file_uploader:
        with st.spinner("🧠 Transcribing and answering..."):
            endpoint = "/voice-chat-audio" if st.session_state.speak_answers else "/voice-chat"
            response = requests.post(
                f"{API_URL}{endpoint}",
                files={"audio": (audio_file_uploader.name, audio_file_uploader,
                                 audio_file_uploader.type or "audio/wav")}
            )
        if response.status_code == 200:
            data = response.json()
            st.session_state.chat_history.append(("You (uploaded audio)", data.get("transcribed", "")))
            st.session_state.chat_history.append(("Bot", data.get("answer", "")))

            audio_url = data.get("audio_url")
            if audio_url:
                play_audio(audio_url)
        else:
            try:
                detail = response.json().get("detail", "Unknown error")
            except Exception:
                detail = response.text
            st.error("❌ Voice processing failed: " + detail)

# === Chat History ===
st.markdown("## 💬 Chat History")
for role, message in st.session_state.chat_history:
    if "You" in role:
        st.markdown(f"**🧑 {role}:** {message}")
    else:
        st.markdown(f"**🤖 {role}:** {message}")
