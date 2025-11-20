from langchain.tools import tool
from langchain_postgres import PGVector
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent


# Example: PGVector retriever
vector_store = PGVector(...)

@tool
def classify_document(doc_ref: str) -> str:
    """Classify document type (policy, loan, tax notice, …)."""
    # resolve doc_ref → text, call classifier / LLM
    return "POLICY_HEALTH"

@tool
def extract_metadata(doc_ref: str) -> dict:
    """Extract key fields like customer_id, policy_number, dates."""
    # resolve doc_ref → text, run extraction prompt / model
    return {"customer_id": "C123", "policy_number": "P-999"}

@tool
def retrieve_document(query: str, customer_id: str):
    """Retrieve chunks for the current customer."""
    return vector_store.similarity_search(
        query, k=3, filter={"customer_id": {"$eq": customer_id}}
    )

@tool
def store_document(doc_ref: str, target_location: str):
    """Store or link the resolved document in S3 / DMS / Azure Blob."""
    ...

llm = ChatOpenAI(model="gpt-4.1")
agent = create_agent(
    model=llm,
    tools=[classify_document, extract_metadata,
           retrieve_document, store_document],
)
