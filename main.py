from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import os
import uuid

# The file to import from is named 'rag_utils'.
from rag_utils import (
    extract_text_from_pdfs,
    chunk_text,
    save_vectors_simple,
    transcribe_with_assemblyai,
    classify_question,
    get_chat_response,
    friendly_agent,
    tts_generate_audio, # NEW: ElevenLabs TTS
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_DIR = "temp_audio"
AUDIO_OUT_DIR = "generated_audio"
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(AUDIO_OUT_DIR, exist_ok=True)

# Serve generated audio files statically at /audio/...
# Docs pattern for static files in FastAPI. 
app.mount("/audio", StaticFiles(directory=AUDIO_OUT_DIR), name="audio")


# === PDF Upload ===
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        text = extract_text_from_pdfs([file.file])
        print("Text extracted")
        chunks = chunk_text(text)
        print("chunk")
        save_vectors_simple(chunks)
        print("vector")
        return {"message": "PDF processed and stored in vector DB."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


# === Voice chat (audio in -> text out) — existing behavior kept
@app.post("/voice-chat")
async def voice_chat(audio: UploadFile = File(...)):
    try:
        uid = str(uuid.uuid4())
        input_audio_path = os.path.join(TEMP_DIR, f"{uid}.wav")
        with open(input_audio_path, "wb") as f:
            f.write(await audio.read())

        question_text = transcribe_with_assemblyai(input_audio_path)
        route = classify_question(question_text)

        if route == "pdf":
            answer_text = get_chat_response(question_text)
        else:
            answer_text = friendly_agent(question_text)

        return JSONResponse({"transcribed": question_text, "answer": answer_text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# === NEW: Voice QA with TTS (audio in -> audio out)
@app.post("/voice-chat-audio")
async def voice_chat_audio(audio: UploadFile = File(...)):
    """
    Accepts an audio question, answers (using PDF RAG or friendly agent), and returns an MP3 URL.
    """
    try:
        uid = str(uuid.uuid4())
        input_audio_path = os.path.join(TEMP_DIR, f"{uid}.wav")
        with open(input_audio_path, "wb") as f:
            f.write(await audio.read())

        # STT with AssemblyAI
        question_text = transcribe_with_assemblyai(input_audio_path)

        # Route question
        route = classify_question(question_text)
        if route == "pdf":
            answer_text = get_chat_response(question_text)
        else:
            answer_text = friendly_agent(question_text)

        # TTS with ElevenLabs -> save MP3 under /audio
        filename, rel_url = tts_generate_audio(answer_text, out_dir=AUDIO_OUT_DIR)
        return JSONResponse({
            "transcribed": question_text,
            "answer": answer_text,
            "audio_url": f"/audio/{filename}"
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# === Text chat (text in -> text out) — existing
@app.get("/chat")
async def text_chat(question: str):
    try:
        route = classify_question(question)
        print(f"Route: {route}")
        if route == "pdf":
            answer_text = get_chat_response(question)
        else:
            answer_text = friendly_agent(question)
        return JSONResponse({"question": question, "answer": answer_text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# === NEW: Text-to-Speech endpoint (text in -> audio out)
@app.post("/tts")
async def tts(text: str = Body(..., embed=True)):
    """
    Convert text to MP3 via ElevenLabs. Returns relative URL to /audio/<file>.
    """
    try:
        filename, rel_url = tts_generate_audio(text, out_dir=AUDIO_OUT_DIR)
        return JSONResponse({"audio_url": f"/audio/{filename}"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))