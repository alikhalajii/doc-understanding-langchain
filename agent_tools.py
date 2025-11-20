from typing import List, TypedDict
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent


# ---- Shared types -----------------------------------------------------------------

class DocumentMetadata(TypedDict, total=False):
    """Structured metadata extracted from business documents."""

    customer_id: str
    policy_number: str
    doc_type: str          # e.g. "POLICY_HEALTH", "LOAN_AGREEMENT", "TAX_NOTICE"
    provider: str
    start_date: str
    end_date: str


# Example: PGVector vector store (indexed during ingestion phase)
vector_store = PGVector(
    embeddings=...,                # e.g. OpenAIEmbeddings(...)
    collection_name="documents",
    connection="postgresql+psycopg://user:pass@host:5432/db",
    use_jsonb=True,
)


# ---- Tools used by the agent ------------------------------------------------------

@tool
def classify_document(doc_ref: str) -> str:
    """
    Classify an uploaded document into a business-relevant type.

    Args:
        doc_ref (str): Internal reference or ID of the uploaded document.

    Returns:
        str: Machine-readable label used for routing, e.g.
             "POLICY_HEALTH", "POLICY_LIFE", "LOAN_AGREEMENT",
             "TAX_NOTICE", or "OTHER".
    """
    # resolve doc_ref → text, call classifier / LLM
    return "POLICY_HEALTH"


@tool
def extract_metadata(doc_ref: str) -> DocumentMetadata:
    """
    Extract key identifiers and attributes from a document.

    Args:
        doc_ref (str): Internal reference or ID of the uploaded document.

    Returns:
        DocumentMetadata: Structured metadata such as customer_id,
        policy_number / contract_id, doc_type, provider, and relevant dates.
    """
    # resolve doc_ref → text, run extraction prompt / model
    return {
        "customer_id": "C123",
        "policy_number": "P-999",
        "doc_type": "POLICY_HEALTH",
    }


@tool
def retrieve_document(query: str, customer_id: str) -> List[Document]:
    """
    Retrieve relevant document chunks for the current customer.

    Args:
        query (str): Natural-language query describing what to retrieve
            (e.g. "the uploaded health policy").
        customer_id (str): Current customer context used as a metadata filter.

    Returns:
        List[Document]: A list of LangChain Document objects containing
        page_content and metadata for the matching chunks.
    """
    return vector_store.similarity_search(
        query,
        k=3,
        filter={"customer_id": {"$eq": customer_id}},
    )


@tool
def store_document(doc_ref: str, target_location: str) -> str:
    """
    Persist a document in the long-term document management system.

    Args:
        doc_ref (str): Resolved internal reference or ID of the document
            that should be stored.
        target_location (str): Logical target location, e.g. a DMS bucket
            or prefix like "customer-dms", "s3://bucket/key-prefix",
            or an Azure Blob container path.

    Returns:
        str: Storage identifier or URL (e.g. S3 key, DMS document ID,
        or Blob URL) that can be logged and returned to the user.
    """
    # resolve doc_ref → bytes / path → write to storage backend
    storage_id = f"{target_location}/some/generated/key"
    return storage_id


# ---- Agent wiring -----------------------------------------------------------------

llm = ChatOpenAI(model="gpt-4.1")

agent = create_agent(
    model=llm,
    tools=[
        classify_document,
        extract_metadata,
        retrieve_document,
        store_document,
    ],
    system_prompt = """
    You are an insurance document understanding agent.

    - Work with uploaded documents (policies, loans, tax notices, …)
    - Classify documents and extract key metadata (customer_id, policy_number, dates)
    - Resolve phrases like "this document" to the correct uploaded document
    - Use tools (classify_document, extract_metadata,
    retrieve_document, store_document) to fulfil the user’s request
    - Always respect customer_id filters and validate before storing
    ...
    """
)
