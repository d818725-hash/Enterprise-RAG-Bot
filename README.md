# Custom Enterprise RAG Bot

An AI-powered document question-answering system using Retrieval-Augmented Generation (RAG).

## Project Overview
This application allows users to upload PDF documents and ask questions about their contents. It retrieves relevant text passages and uses a Large Language Model to generate contextual answers with source references.

## Technologies Used
- Python
- Streamlit
- PyMuPDF
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Groq API

## Main Features
- Upload and process multiple PDF documents.
- Extract text and divide it into chunks.
- Retrieve relevant information using TF-IDF and cosine similarity.
- Generate answers using a Groq-hosted language model.
- Display document names and page references.
- Handle questions when relevant information is unavailable.

## How to Run

1. Install Python 3.11.
2. Install the required libraries.
3. Run the application:

   streamlit run app.py

4. Enter your Groq API key in the application sidebar.
5. Upload PDF documents and ask questions.

## Project Author
Abhishek Debnath

Brainware University  
B.Tech – Computer Science and Engineering (AI & ML)
