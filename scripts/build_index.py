"""Builds the FAISS index from the portfolio data. Run after the site data changes:

    node scripts/extract_knowledge.js ../yogesh-portfolio/index.html
    python scripts/build_index.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_openai import OpenAIEmbeddings  # noqa: E402

from app.knowledge import build_documents  # noqa: E402

load_dotenv()
docs = build_documents()
store = FAISS.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"))
out = Path(__file__).resolve().parents[1] / "app" / "data" / "faiss_index"
store.save_local(str(out))
print(f"indexed {len(docs)} chunks -> {out}")
