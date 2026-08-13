# PDF RAG System

A local, no-vector-DB-server RAG pipeline: PDF -> chunk -> embed -> FAISS index -> retrieve -> Azure OpenAI answer.

Matches the two-stage design from your diagrams:

**Stage 1 — Build the index (run once per PDF, or whenever the PDF changes)**
```
PDF documents -> Chunking (with overlap) -> Embedding model (BAAI/bge-large-en-v1.5) -> FAISS index build
```

**Stage 2 — Ask questions (run anytime after the index exists)**
```
User query -> Query embedding -> FAISS top-k retrieval -> Context assembly -> Azure OpenAI answer
                                                                     (fallback: print raw context on failure)
```

## 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in this folder (or export as environment variables) with your Azure OpenAI credentials:

```
AZURE_OPENAI_ENDPOINT=https://<your-resource-name>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-key>
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_DEPLOYMENT=gpt-4.1
```

`AZURE_OPENAI_DEPLOYMENT` must match the **deployment name** you gave the model in Azure AI Foundry/Azure OpenAI Studio, not necessarily the raw model name.

## 2. Add your book

Drop the PDF(s) into `./data/pdfs/`:

```bash
mkdir -p data/pdfs
cp /path/to/your_book.pdf data/pdfs/
```

You can put more than one PDF in there — they all get indexed together, and every retrieved chunk carries its source filename + page number so you always know which book/page an answer came from.

## 3. Build the index

```bash
python build_index.py
```

This will:
1. Extract text page-by-page from every PDF in `data/pdfs/`.
2. Chunk the text with overlap (`CHUNK_SIZE_WORDS=350`, `CHUNK_OVERLAP_WORDS=60` in `config.py`).
3. Embed every chunk with `BAAI/bge-large-en-v1.5` (downloads automatically on first run, ~1.3GB).
4. Build a FAISS `IndexFlatIP` (cosine similarity via normalized vectors) and write:
   - `data/index/index.faiss` — the vector index (this replaces a "vector DB server" — it's just a local file)
   - `data/index/metadata.jsonl` — one JSON line per chunk: text, source PDF, page range, chunk id

For a 400-page PDF, expect roughly 800–1,500 chunks depending on formatting, and a few minutes to embed on CPU (faster with a GPU).

## 4. Ask questions

```bash
python query_rag.py "What does chapter 3 say about X?"
```

or run it interactively:

```bash
python query_rag.py
> What is the main argument of the book?
> exit
```

Each query is embedded with the **same** `bge-large-en-v1.5` model (as you asked), the top-5 most similar chunks are pulled from FAISS, stitched into a context block with page citations, and sent to your Azure OpenAI deployment. If the Azure call fails for any reason (bad key, quota, deployment name typo, no network), the script doesn't crash — it prints the raw retrieved context instead, so you still get something useful.

## 5. Query via FastAPI (HTTP)

If you want to call your RAG from frontend/backend apps, run the API wrapper:

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Open API docs:

```text
http://localhost:8000/docs
```

Health check:

```bash
curl http://localhost:8000/health
```

Query endpoint:

```bash
curl -X POST http://localhost:8000/query \
   -H "Content-Type: application/json" \
   -d '{"query":"What is chapter 12 about?","top_k":5}'
```

Response includes:
1. `answer` (if Azure generation succeeded)
2. `answer_error` (if generation failed)
3. `retrieved_chunks` with chunk id, source, pages, and similarity score

## Tuning knobs (all in `config.py`)

| Setting | Default | Notes |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | Swap to `BAAI/bge-m3` if you hit truncation on long chunks (512-token limit on bge-large vs 8192 on bge-m3) |
| `CHUNK_SIZE_WORDS` | 350 | ~450-480 tokens; stays safely under bge-large's 512-token ceiling |
| `CHUNK_OVERLAP_WORDS` | 60 | Prevents losing context that straddles a chunk boundary |
| `TOP_K` | 5 | How many chunks get sent to the LLM per question. Raise to 8-10 if answers feel incomplete, at the cost of a longer/more expensive prompt |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-4.1` | Swap to `gpt-4o-mini` for a cheaper/faster deployment |

## Why these choices

- **`bge-large-en-v1.5` for both indexing and querying**: using the same model for both sides is required — embeddings from two different models live in different vector spaces and are not comparable.
- **The BGE-specific query prefix** (`"Represent this sentence for searching relevant passages: "`) in `query_rag.py`: BGE models were trained with this instruction on the query side only. Skipping it measurably hurts retrieval quality. Passages/chunks are embedded without it.
- **`IndexFlatIP` + L2-normalized vectors** instead of `IndexFlatL2`: this makes FAISS's inner product equivalent to cosine similarity, which is what BGE models are trained/evaluated with.
- **No separate vector database**: FAISS's `index.faiss` file is your local vector store. `metadata.jsonl` is the lookup table that turns a FAISS vector id back into readable text + page number. No server, no Docker, no API keys needed for this part.

## Scaling notes for larger corpora later

If you eventually index many books instead of one, two things change:
1. `IndexFlatIP` does exact brute-force search — fine up to a few hundred thousand chunks. Beyond that, switch to `faiss.IndexIVFFlat` or `IndexHNSWFlat` for approximate (much faster) search.
2. Consider `BAAI/bge-m3`'s 8192-token context so long chunks (dense tables, long footnotes) don't get silently truncated.

## Known limitation

This pipeline extracts the text layer of a PDF via `pypdf`. **Scanned PDFs with no embedded text** (i.e. pure images of pages) will produce empty pages and get skipped with a warning — you'd need an OCR step (e.g. `pytesseract`) first for those.
