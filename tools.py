"""
NexusRCM — Adaptive Retrieval Tools
Three-tier retrieval: fast vector search → deep rerank → web fallback.
Each tool is exposed to the LangGraph ToolNode.
"""
import os
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from langchain_voyageai import VoyageAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_core.tools import tool

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise EnvironmentError("MONGO_URI is not set. Add it to your .env file.")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY")

# ── Shared clients (module-level singletons) ──────────────────────────────
_client = None
_vector_store = None


def _get_vector_store() -> MongoDBAtlasVectorSearch:
    global _client, _vector_store
    if _vector_store is None:
        _client = MongoClient(MONGO_URI, server_api=ServerApi("1"))
        collection = _client["NexusRCM"]["knowledge_base"]
        embeddings = VoyageAIEmbeddings(
            model="voyage-3",
            voyage_api_key=VOYAGE_API_KEY,
        )
        _vector_store = MongoDBAtlasVectorSearch(
            collection=collection,
            embedding=embeddings,
            index_name="vector_index",
        )
    return _vector_store


# ── Tool 1: Standard Vector Search ───────────────────────────────────────
@tool
def search_billing_rules(query: str) -> str:
    """
    Search the hospital knowledge base for payer rules, ICD-10 codes,
    CPT codes, prior auth requirements, and billing guidelines.
    Use this as the first retrieval step for any billing or coding question.
    """
    vs = _get_vector_store()
    docs = vs.similarity_search(query, k=4)
    if not docs:
        return "No relevant billing rules found for this query."
    results = []
    for i, doc in enumerate(docs, 1):
        payer = doc.metadata.get("payer", "Unknown")
        category = doc.metadata.get("category", "general")
        results.append(f"[Rule {i} | {payer} | {category}]\n{doc.page_content}")
    return "\n\n".join(results)


# ── Tool 2: Deep Reranked Search ──────────────────────────────────────────
@tool
def power_search(query: str) -> str:
    """
    Deep search for high-stakes billing decisions using Voyage AI reranking.
    Fetches 10 candidate rules from MongoDB Atlas Vector Search, then reranks
    them for precision. Use this when standard search returns ambiguous results
    or when the claim is high-value / denial-risk.
    """
    vs = _get_vector_store()
    initial_docs = vs.similarity_search(query, k=10)

    if not initial_docs:
        return "No billing rules found for deep search."

    # Attempt Voyage reranking; fall back to top-3 from vector search
    try:
        from langchain_voyageai import VoyageAIRerank
        reranker = VoyageAIRerank(
            model="rerank-2",
            voyage_api_key=VOYAGE_API_KEY,
            top_k=3,
        )
        reranked = reranker.compress_documents(initial_docs, query)
        docs_to_use = reranked if reranked else initial_docs[:3]
        label = "RERANKED"
    except Exception:
        docs_to_use = initial_docs[:3]
        label = "TOP-VECTOR"

    results = []
    for i, doc in enumerate(docs_to_use, 1):
        payer = doc.metadata.get("payer", "Unknown")
        category = doc.metadata.get("category", "general")
        results.append(f"[{label} {i} | {payer} | {category}]\n{doc.page_content}")
    return "\n\n".join(results)


# ── Tool 3: Denial Code Lookup ─────────────────────────────────────────────
@tool
def lookup_denial_resolution(denial_code: str) -> str:
    """
    Look up the resolution strategy for a specific claim denial code (e.g., CO-11, CO-97).
    Returns the cause, resolution steps, and whether an appeal is viable.
    """
    vs = _get_vector_store()
    docs = vs.similarity_search(f"denial code {denial_code} resolution", k=3)
    if not docs:
        return f"No resolution found for denial code {denial_code}. Escalate to billing specialist."
    results = []
    for doc in docs:
        if "denial" in doc.metadata.get("category", ""):
            results.append(doc.page_content)
    return "\n\n".join(results) if results else docs[0].page_content


# ── Tool 4: Prior Auth Checker ────────────────────────────────────────────
@tool
def check_prior_auth_requirement(procedure: str, payer: str) -> str:
    """
    Check whether a specific procedure or service requires prior authorization
    from a given payer (e.g., Aetna, UnitedHealth, BCBS).
    Returns the PA requirement, submission portal, and turnaround time if applicable.
    """
    vs = _get_vector_store()
    query = f"{payer} prior authorization {procedure}"
    docs = vs.similarity_search(query, k=3)
    if not docs:
        return f"No prior auth policy found for {procedure} with {payer}. Assume PA required; verify with payer."
    return "\n\n".join(d.page_content for d in docs[:2])
