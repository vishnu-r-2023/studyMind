import os
import tempfile
import speech_recognition as sr
import gradio as gr

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain_classic.chains import RetrievalQA

# ============================================================
# CONFIG
# ============================================================

# Set your Gemini API Key
os.environ["GOOGLE_API_KEY"] = "AIzaSyBJGhDn4Mxl0s5AVH4YKhS4xN3X95qqaAk"
MODEL_NAME = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")

DB_DIR = "./study_db"

# ============================================================
# EMBEDDINGS + VECTOR DB
# ============================================================

embeddings = None
vectorstore = None
retriever = None


def get_embeddings():
    global embeddings

    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    return embeddings


def get_vectorstore():
    global vectorstore

    if vectorstore is None:
        vectorstore = Chroma(
            persist_directory=DB_DIR,
            embedding_function=get_embeddings()
        )

    return vectorstore


def get_retriever():
    global retriever

    if retriever is None:
        retriever = get_vectorstore().as_retriever(search_kwargs={"k": 4})

    return retriever

# ============================================================
# GEMINI MODEL
# ============================================================

llm = None


def get_llm():
    global llm

    if llm is None:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except Exception as exc:
            raise RuntimeError(
                "Failed to import langchain_google_genai. "
                "Try reinstalling dependencies with: pip install -r requirements.txt"
            ) from exc

        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            temperature=0.3
        )

    return llm

# ============================================================
# LOAD DOCUMENTS
# ============================================================

def load_document(file_path):

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)

    elif ext == ".docx":
        loader = UnstructuredWordDocumentLoader(file_path)

    elif ext == ".pptx":
        loader = UnstructuredPowerPointLoader(file_path)

    elif ext == ".txt":
        loader = TextLoader(file_path)

    else:
        return None

    return loader.load()

# ============================================================
# PROCESS FILE
# ============================================================

def process_file(file):

    if file is None:
        return "No file uploaded"

    docs = load_document(file.name)

    if docs is None:
        return "Unsupported file type"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    get_vectorstore().add_documents(chunks)

    return f"✅ Added {len(chunks)} chunks to knowledge base"

# ============================================================
# NORMAL QA
# ============================================================

def ask_question(question):

    if not question or not question.strip():
        return "Please enter a question."

    qa = RetrievalQA.from_chain_type(
        llm=get_llm(),
        retriever=get_retriever()
    )

    try:
        response = qa.invoke({"query": question})
    except Exception as exc:
        return (
            "Error while answering. Check GOOGLE_API_KEY and model name. "
            f"Current model: {MODEL_NAME}. Details: {exc}"
        )

    return response.get("result", "No answer returned.")

# ============================================================
# SUMMARIZER
# ============================================================

def generate_summary(topic):

    docs = get_retriever().invoke(topic)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    Summarize the following study material clearly for students.

    Context:
    {context}
    """

    response = get_llm().invoke(prompt)

    return response.content

# ============================================================
# MCQ GENERATOR
# ============================================================

def generate_mcqs(topic):

    docs = get_retriever().invoke(topic)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    Generate 5 multiple choice questions from this content.

    Include:
    - Question
    - 4 options
    - Correct answer

    Context:
    {context}
    """

    response = get_llm().invoke(prompt)

    return response.content

# ============================================================
# FLASHCARD GENERATOR
# ============================================================

def generate_flashcards(topic):

    docs = get_retriever().invoke(topic)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    Create flashcards from the following content.

    Format:
    Q:
    A:

    Context:
    {context}
    """

    response = get_llm().invoke(prompt)

    return response.content

# ============================================================
# EXPLAIN LIKE I'M 5
# ============================================================

def explain_simple(topic):

    docs = get_retriever().invoke(topic)

    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
    Explain this topic like I'm 5 years old.

    Use:
    - simple words
    - examples
    - analogies

    Context:
    {context}
    """

    response = get_llm().invoke(prompt)

    return response.content

# ============================================================
# VOICE INPUT
# ============================================================

def voice_to_text():

    recognizer = sr.Recognizer()

    with sr.Microphone() as source:

        print("Listening...")

        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        return text

    except:
        return "Could not understand audio"

# ============================================================
# GRADIO UI
# ============================================================

with gr.Blocks(title="StudyMate AI") as demo:

    gr.Markdown("# 📚 StudyMate AI")
    gr.Markdown("Your AI-Powered Study Assistant")

    with gr.Row():

        with gr.Column(scale=1):

            file_upload = gr.File(
                label="Upload Study Material"
            )

            upload_status = gr.Textbox(
                label="Upload Status"
            )

            upload_btn = gr.Button("Process File")

            upload_btn.click(
                process_file,
                inputs=file_upload,
                outputs=upload_status
            )

        with gr.Column(scale=2):

            question = gr.Textbox(
                label="Ask a Question"
            )

            answer = gr.Textbox(
                label="Answer",
                lines=10
            )

            ask_btn = gr.Button("Ask")

            ask_btn.click(
                ask_question,
                inputs=question,
                outputs=answer
            )

    gr.Markdown("## ✨ AI Features")

    with gr.Row():

        summary_topic = gr.Textbox(label="Topic")

        summary_output = gr.Textbox(
            label="Summary",
            lines=10
        )

        summary_btn = gr.Button("Generate Summary")

        summary_btn.click(
            generate_summary,
            inputs=summary_topic,
            outputs=summary_output
        )

    with gr.Row():

        mcq_topic = gr.Textbox(label="MCQ Topic")

        mcq_output = gr.Textbox(
            label="Generated MCQs",
            lines=12
        )

        mcq_btn = gr.Button("Generate MCQs")

        mcq_btn.click(
            generate_mcqs,
            inputs=mcq_topic,
            outputs=mcq_output
        )

    with gr.Row():

        flash_topic = gr.Textbox(label="Flashcard Topic")

        flash_output = gr.Textbox(
            label="Flashcards",
            lines=12
        )

        flash_btn = gr.Button("Generate Flashcards")

        flash_btn.click(
            generate_flashcards,
            inputs=flash_topic,
            outputs=flash_output
        )

    with gr.Row():

        eli5_topic = gr.Textbox(
            label="Explain Like I'm 5"
        )

        eli5_output = gr.Textbox(
            label="Simple Explanation",
            lines=10
        )

        eli5_btn = gr.Button("Explain")

        eli5_btn.click(
            explain_simple,
            inputs=eli5_topic,
            outputs=eli5_output
        )

demo.launch()