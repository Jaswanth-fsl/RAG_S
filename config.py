"""
Central configuration for the PDF RAG system.
Edit these values (or override with environment variables) instead of
hunting through the pipeline scripts.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # allows a local .env file for secrets like the Azure key

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PDF_DIR = os.getenv("PDF_DIR", "./data/pdfs")          # folder with your PDF(s)
INDEX_DIR = os.getenv("INDEX_DIR", "./data/index")      # where index.faiss + metadata.jsonl live
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "index.faiss")
METADATA_PATH = os.path.join(INDEX_DIR, "metadata.jsonl")

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
# Used for BOTH chunk embedding (index build) and query embedding, as requested.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")

# BGE models were trained with an instruction prefix on the QUERY side only.
# Leaving this empty hurts retrieval quality noticeably - keep it.
# (bge-m3 does not need this prefix; set to "" if you switch models.)
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Max tokens/words the embedding model can safely take per chunk.
# bge-large-en-v1.5 hard-truncates at 512 tokens - we stay comfortably under that.
EMBEDDING_MAX_TOKENS = 480

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE_WORDS = 350       # ~roughly 450-480 tokens for English text
CHUNK_OVERLAP_WORDS = 60     # keeps context continuous across chunk boundaries

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K = 5                    # how many chunks to retrieve per query

# ---------------------------------------------------------------------------
# Azure OpenAI (answer generation)
# ---------------------------------------------------------------------------
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.1")  # your deployment name in Azure
