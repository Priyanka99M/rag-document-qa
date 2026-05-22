# ── RAG Document Q&A System ──────────────────────────────────
# Built for: Cerebrone.ai GenAI Intern Portfolio
# Stack: Python, LangChain, FAISS, HuggingFace, Sentence Transformers

import os
import warnings
warnings.filterwarnings('ignore')

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

print("✅ Libraries imported")

# ── Step 1: Load PDF ─────────────────────────────────────────
print("\n── Step 1: Loading PDF document...")

loader = PyPDFLoader("document.pdf")
pages  = loader.load()

print(f"✅ Loaded {len(pages)} pages from document.pdf")

# ── Step 2: Split into chunks ────────────────────────────────
print("\n── Step 2: Splitting into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size    = 500,
    chunk_overlap = 50
)

chunks = splitter.split_documents(pages)
print(f"✅ Split into {len(chunks)} chunks")
print(f"   Sample chunk: {chunks[0].page_content[:150]}...")

# ── Step 3: Create embeddings ────────────────────────────────
print("\n── Step 3: Creating embeddings using HuggingFace...")
print("   Downloading model first time — takes 1-2 mins...")

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

print("✅ Embedding model loaded")

# ── Step 4: Store in FAISS vector database ───────────────────
print("\n── Step 4: Storing embeddings in FAISS vector database...")

vectorstore = FAISS.from_documents(chunks, embeddings)
vectorstore.save_local("faiss_index")

print("✅ FAISS vector database created and saved")
print(f"   Total vectors stored: {len(chunks)}")

# ── Step 5: Query function ───────────────────────────────────
def answer_question(question, k=3):
    print(f"\n❓ Question: {question}")
    print("─" * 50)

    relevant_docs = vectorstore.similarity_search(question, k=k)

    print(f"📄 Top {k} relevant chunks found:")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"\n  Chunk {i} (Page {doc.metadata.get('page', 'N/A')}):")
        print(f"  {doc.page_content[:300]}...")

    combined = " ".join([doc.page_content for doc in relevant_docs])
    sentences = combined.split(".")
    answer_sentences = [s.strip() for s in sentences
                       if any(word.lower() in s.lower()
                       for word in question.lower().split())
                       and len(s.strip()) > 30][:3]

    print(f"\n💡 Extracted Answer:")
    if answer_sentences:
        for sent in answer_sentences:
            print(f"  → {sent}.")
    else:
        print(f"  → {sentences[0].strip()}.")

    return relevant_docs

# ── Step 6: Test with questions ──────────────────────────────
print("\n" + "=" * 60)
print("RAG PIPELINE — QUESTION ANSWERING")
print("=" * 60)

questions = [
    "What is the Transformer architecture?",
    "How does attention mechanism work?",
    "What is multi-head attention?",
    "What are the results of the Transformer model?",
    "What is positional encoding?"
]

for question in questions:
    answer_question(question)
    print("\n" + "=" * 60)

# ── Summary ──────────────────────────────────────────────────
print(f"""
╔══════════════════════════════════════════════════════════════╗
║          RAG DOCUMENT Q&A SYSTEM — SUMMARY                  ║
╠══════════════════════════════════════════════════════════════╣
║  Document       : Attention Is All You Need (2017)          ║
║  Pages loaded   : {len(pages)} pages                                ║
║  Chunks created : {len(chunks)} chunks                              ║
║  Embedding model: all-MiniLM-L6-v2 (HuggingFace)           ║
║  Vector DB      : FAISS (Meta AI)                           ║
║  Questions asked: {len(questions)} questions                            ║
╠══════════════════════════════════════════════════════════════╣
║  RAG PIPELINE:                                              ║
║  PDF → Chunks → Embeddings → FAISS → Similarity Search     ║
║  → Context Retrieval → Extractive Answer Generation         ║
╚══════════════════════════════════════════════════════════════╝
""")

print("✅ RAG system complete!")