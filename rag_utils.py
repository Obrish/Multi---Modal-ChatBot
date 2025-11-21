import os
import uuid
import pdfplumber
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain.schema import AIMessage, HumanMessage
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv
import assemblyai as aai
from elevenlabs.client import ElevenLabs

from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()

# === API keys for AssemblyAI & ElevenLabs ===
aai.settings.api_key = os.getenv("ASSEMBLYAI_API_KEY")
if not aai.settings.api_key:
    raise RuntimeError("❌ ASSEMBLYAI_API_KEY not set in environment variables. Please add it to your .env file.")

ELEVEN_API_KEY = os.getenv("ELEVEN_API_KEY")
if not ELEVEN_API_KEY:
    raise RuntimeError("❌ ELEVEN_API_KEY not set in environment variables. Please add it to your .env file.")

# Initialize ElevenLabs client
eleven_client = ElevenLabs(api_key=ELEVEN_API_KEY)

# ElevenLabs config
ELEVEN_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb" # "Rachel" voice
ELEVEN_MODEL_ID = "eleven_multilingual_v2"

# === Offline embeddings and chat model ===
_embeddings = OllamaEmbeddings(model="mxbai-embed-large") # Offline embeddings
_model = ChatOllama(model="llama3", temperature=0) # Offline LLM
_index_path = "faiss_index"

# === Memory ===
pdf_memory = ConversationBufferMemory(return_messages=True)
friendly_memory = ConversationBufferMemory(return_messages=True)

# === Extract text from PDF ===
def extract_text_from_pdfs(pdf_files):
    text = ""
    for file in pdf_files:
        with pdfplumber.open(file) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
                text += "\n"
    return text

# === Chunk text ===
def chunk_text(text, chunk_size=800, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

# === Save vectors ===
def save_vectors_simple(chunks):
    vector_store = FAISS.from_texts(chunks, embedding=_embeddings)
    print(vector_store)
    vector_store.save_local(_index_path)

# === Classify question ===
def classify_question(question):
    classifier_prompt = PromptTemplate(
        template="""
        Classify the question below as either 'friendly' or 'pdf'.
        If it relates to uploaded documents or technical context, return 'pdf'.
        Otherwise, return 'friendly'.

        Question:
        {question}

        Answer:
        """,
        input_variables=["question"]
    )
    chain = classifier_prompt | _model
    result = chain.invoke({"question": question})
    classification = result.content.strip().lower()
    return "pdf" if "pdf" in classification else "friendly"

# === RAG Answer ===
def get_chat_response(question: str) -> str:
    # A more robust check for the vector store directory
    print(f"Checking for vector store at: {_index_path}")
    if not os.path.exists(_index_path):
        raise ValueError("Vector store not found. Please upload and process a PDF first.")

    vectordb = FAISS.load_local(_index_path, _embeddings, allow_dangerous_deserialization=True)
    retriever = vectordb.as_retriever()
    print("Retriever created")

    docs = retriever.get_relevant_documents(question)
    context_text = "\n\n".join([doc.page_content for doc in docs])

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant. Use the following context to answer the question.
        If the answer isn't found in the context, say "I don't know".

        Context:
        {context}

        Chat History:
        {history}

        Question:
        {question}

        Answer:
        """,
        input_variables=["context", "history", "question"]
    )

    chain = {
        "context": lambda x: x["context"],
        "history": lambda x: x["history"],
        "question": lambda x: x["question"]
    } | prompt | _model

    chat_history = pdf_memory.load_memory_variables({})["history"]
    result = chain.invoke({
        "context": context_text,
        "history": chat_history,
        "question": question
    })

    pdf_memory.chat_memory.add_user_message(question)
    pdf_memory.chat_memory.add_ai_message(result.content)
    return result.content

# === Friendly Chat ===
def friendly_agent(question: str) -> str:
    prompt = PromptTemplate(
        template="""
        You are a friendly chatbot. Engage in light, supportive conversation.

        Chat History:
        {history}

        User: {question}
        Bot:
        """,
        input_variables=["history", "question"]
    )

    chain = {
        "history": lambda x: x["history"],
        "question": lambda x: x["question"]
    } | prompt | _model

    history = friendly_memory.load_memory_variables({})["history"]
    result = chain.invoke({
        "history": history,
        "question": question
    })

    friendly_memory.chat_memory.add_user_message(question)
    friendly_memory.chat_memory.add_ai_message(result.content)
    return result.content

# === Transcribe audio (STT) ===
def transcribe_with_assemblyai(audio_path):
    transcriber = aai.Transcriber()
    transcript = transcriber.transcribe(audio_path)
    if not transcript.text.strip():
        raise ValueError("No speech recognized.")
    return transcript.text.strip()

# === ElevenLabs TTS helper ===
def tts_generate_audio(text: str, out_dir: str = "generated_audio"):
    """
    Convert text to speech via ElevenLabs and save an MP3 in out_dir.
    Returns: (filename, rel_url)
    """
    os.makedirs(out_dir, exist_ok=True)
    uid = str(uuid.uuid4())
    filename = f"{uid}.mp3"
    out_path = os.path.join(out_dir, filename)

    audio = eleven_client.text_to_speech.convert(
        text=text,
        voice_id=ELEVEN_VOICE_ID,
        model_id=ELEVEN_MODEL_ID,
        output_format="mp3_44100_128",
    )

    with open(out_path, "wb") as f:
        for chunk in audio:
            f.write(chunk)

    return filename, f"/audio/{filename}"