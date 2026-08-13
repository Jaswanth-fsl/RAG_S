"""
Stage 2 of the pipeline (matches your second diagram):

    User query -> Query embedding -> FAISS top-k retrieval -> Context assembly
                                                                       |
                                                                       v
                                          Azure OpenAI answer (fallback: print raw context on failure)

Usage:
    python query_rag.py "What does the book say about X?"
    python query_rag.py               # interactive loop
"""
import argparse
import json
import sys

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config

# Azure client is created lazily so the retrieval-only part of this script
# still works even if you haven't set your Azure keys yet.
_azure_client = None


def get_azure_client():
    global _azure_client
    if _azure_client is None:
        from openai import AzureOpenAI
        if not config.AZURE_OPENAI_ENDPOINT or not config.AZURE_OPENAI_API_KEY:
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY not set. "
                "Put them in a .env file or as environment variables."
            )
        _azure_client = AzureOpenAI(
            azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
            api_key=config.AZURE_OPENAI_API_KEY,
            api_version=config.AZURE_OPENAI_API_VERSION,
        )
    return _azure_client


def load_index_and_metadata():
    index = faiss.read_index(config.FAISS_INDEX_PATH)
    metadata = {}
    with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            metadata[record["vector_id"]] = record
    return index, metadata


def embed_query(model: SentenceTransformer, query: str) -> np.ndarray:
    # Same model used for both chunk embedding and query embedding, as requested.
    # The instruction prefix below is BGE-specific and boosts retrieval quality
    # noticeably - it tells the model "this text is a search query, not a passage".
    prefixed = config.BGE_QUERY_INSTRUCTION + query
    vec = model.encode(
        [prefixed],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    return vec


def retrieve(index, metadata, query_vec: np.ndarray, top_k: int):
    scores, ids = index.search(query_vec, top_k)
    results = []
    for score, vec_id in zip(scores[0], ids[0]):
        if vec_id == -1:
            continue
        record = metadata[int(vec_id)]
        results.append({**record, "score": float(score)})
    return results


def assemble_context(results) -> str:
    parts = []
    for r in results:
        page_ref = (
            f"p.{r['page_start']}" if r["page_start"] == r["page_end"]
            else f"p.{r['page_start']}-{r['page_end']}"
        )
        parts.append(f"[Source: {r['source']}, {page_ref}]\n{r['text']}")
    return "\n\n---\n\n".join(parts)


SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "provided book excerpts. If the excerpts do not contain the answer, "
    "say so clearly instead of guessing. Cite the page number(s) you used."
)


def answer_with_azure(query: str, context: str) -> str:
    client = get_azure_client()
    user_prompt = (
        f"Book excerpts:\n\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Answer using only the excerpts above, and mention the page number(s) you drew from."
    )
    response = client.chat.completions.create(
        model=config.AZURE_OPENAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


def query_once(model, index, metadata, query: str, top_k: int = None):
    k = top_k if top_k is not None else config.TOP_K
    query_vec = embed_query(model, query)
    results = retrieve(index, metadata, query_vec, k)

    if not results:
        return {
            "query": query,
            "results": [],
            "context": "",
            "answer": None,
            "answer_error": None,
            "fallback_context": None,
        }

    context = assemble_context(results)

    answer = None
    answer_error = None
    fallback_context = None
    try:
        answer = answer_with_azure(query, context)
    except Exception as e:
        answer_error = str(e)
        fallback_context = context

    return {
        "query": query,
        "results": results,
        "context": context,
        "answer": answer,
        "answer_error": answer_error,
        "fallback_context": fallback_context,
    }


def run_query(model, index, metadata, query: str):
    payload = query_once(model, index, metadata, query)
    results = payload["results"]

    if not results:
        print("No relevant chunks found in the index.")
        return

    print(f"\nTop {len(results)} retrieved chunks:")
    for r in results:
        print(f"  - {r['chunk_id']} (score={r['score']:.3f}, page {r['page_start']}-{r['page_end']})")

    if payload["answer"] is not None:
        print("\n=== Answer ===")
        print(payload["answer"])
    else:
        # Fallback per your diagram: if Azure OpenAI fails (bad key, network,
        # quota, deployment not found, etc.) don't crash - show the raw
        # retrieved context so the user still gets something useful.
        print(f"\n[Azure OpenAI call failed: {payload['answer_error']}]")
        print("Falling back to raw retrieved context:\n")
        print(payload["fallback_context"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="Question to ask. Omit for interactive mode.")
    args = parser.parse_args()

    print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    model = SentenceTransformer(config.EMBEDDING_MODEL)

    print("Loading FAISS index and metadata...")
    index, metadata = load_index_and_metadata()
    print(f"Index has {index.ntotal} vectors.")

    if args.query:
        run_query(model, index, metadata, args.query)
        return

    print("\nInteractive mode. Type a question, or 'exit' to quit.")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in {"exit", "quit"}:
            break
        run_query(model, index, metadata, query)


if __name__ == "__main__":
    main()
