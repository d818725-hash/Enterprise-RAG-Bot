import streamlit as st
import fitz
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🏢 Enterprise AI Document Assistant")
st.caption("Custom Enterprise RAG | Ask questions from your company documents")

# ---------- TEXT PROCESSING ----------

def extract_pdf(file):
    doc = fitz.open(stream=file.getvalue(), filetype="pdf")
    pages = []

    for page_num, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({
                "text": text,
                "source": file.name,
                "page": page_num + 1
            })

    return pages


def create_chunks(pages, chunk_size=180, overlap=30):
    chunks = []

    for page in pages:
        words = page["text"].split()

        for start in range(0, len(words), chunk_size - overlap):
            section = " ".join(words[start:start + chunk_size])

            if section.strip():
                chunks.append({
                    "text": section,
                    "source": page["source"],
                    "page": page["page"]
                })

    return chunks


# ---------- DOCUMENT RETRIEVAL ----------

def retrieve_documents(question, chunks, vectorizer, matrix):
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, matrix).flatten()

    top_indices = scores.argsort()[::-1][:3]

    results = []

    for index in top_indices:
        if scores[index] > 0:
            result = chunks[index].copy()
            result["score"] = float(scores[index])
            results.append(result)

    return results


# ---------- AI GENERATION ----------

def generate_answer(question, results, api_key):
    if not results:
        return "I couldn't find relevant information in the uploaded documents."

    context = "\n\n".join(
        f"Source: {item['source']}, Page: {item['page']}\n{item['text']}"
        for item in results
    )

    if not api_key:
        return (
            "AI API key not configured. Here is the relevant "
            "retrieved information:\n\n" + context
        )

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an enterprise document assistant. "
                        "Answer only using the provided document context. "
                        "If the answer is missing, say you cannot find it. "
                        "Never invent company policies or facts."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"DOCUMENT CONTEXT:\n{context}\n\n"
                        f"QUESTION: {question}"
                    )
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    except Exception as error:
        return (
            "AI generation is currently unavailable. "
            "Retrieved document information:\n\n"
            + context + f"\n\nTechnical detail: {error}"
        )


# ---------- SIDEBAR ----------

with st.sidebar:
    st.header("⚙️ Admin Panel")

    api_key = st.text_input(
        "Groq API Key (optional)",
        type="password",
        help="Paste your Groq API key here to enable AI-generated answers."
    )

    st.divider()

    st.subheader("📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload company PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        type="primary",
        use_container_width=True
    )


# ---------- PROCESS DOCUMENTS ----------

if process_button:
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Reading and processing documents..."):
            try:
                all_pages = []

                for file in uploaded_files:
                    all_pages.extend(extract_pdf(file))

                chunks = create_chunks(all_pages)

                if not chunks:
                    st.error("No readable text found in these PDFs.")
                else:
                    vectorizer = TfidfVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2)
                    )

                    matrix = vectorizer.fit_transform(
                        [chunk["text"] for chunk in chunks]
                    )

                    st.session_state.chunks = chunks
                    st.session_state.vectorizer = vectorizer
                    st.session_state.matrix = matrix
                    st.session_state.processed = True
                    st.session_state.messages = []

                    st.success(
                        f"Successfully processed {len(uploaded_files)} "
                        f"PDF(s) and created {len(chunks)} text chunks!"
                    )

            except Exception as error:
                st.error(f"Processing error: {error}")


# ---------- DASHBOARD ----------

if st.session_state.get("processed", False):

    chunks = st.session_state.chunks

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", len(set(c["source"] for c in chunks)))
    col2.metric("Text Chunks", len(chunks))
    col3.metric("Search Engine", "TF-IDF")

    st.divider()

    st.subheader("💬 Ask Your Documents")

    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("📚 View Sources"):
                    for source in message["sources"]:
                        st.write(
                            f"📄 {source['source']} | "
                            f"Page {source['page']} | "
                            f"Relevance: {source['score']:.3f}"
                        )

    question = st.chat_input(
        "Ask something about your uploaded documents..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):

                results = retrieve_documents(
                    question,
                    chunks,
                    st.session_state.vectorizer,
                    st.session_state.matrix
                )

                answer = generate_answer(
                    question,
                    results,
                    api_key
                )

                st.markdown(answer)

                if results:
                    with st.expander("📚 Retrieved Sources"):
                        for item in results:
                            st.write(
                                f"📄 {item['source']} | "
                                f"Page {item['page']} | "
                                f"Relevance: {item['score']:.3f}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": results
                })

else:
    st.info(
        "👈 Upload your company PDF documents from the sidebar "
        "and click Process Documents to begin."
    )

    st.markdown("""
    ### 🚀 Project Capabilities

    - PDF document extraction
    - Automatic text chunking
    - TF-IDF vectorization
    - Similarity-based document retrieval
    - AI-powered question answering
    - Source document references

    **Powered by Python, Streamlit, Scikit-learn and Groq.**
    """)