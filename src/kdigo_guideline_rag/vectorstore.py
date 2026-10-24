"""The Chroma collection the graph retrieves from and ingestion writes to.

Kept apart from ``ingest/`` so the served graph imports only Chroma and Voyage,
not the PDF parsing stack (Docling, PyMuPDF): the deployed API image installs
the package without the ``ingest`` extra.
"""

import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_voyageai import VoyageAIEmbeddings

COLLECTION_NAME = "kdigo_guidelines"
EMBEDDING_MODEL = "voyage-4"


def get_vectorstore(reset: bool = False) -> Chroma:
    """Open the Chroma collection backing the RAG pipeline.

    Args:
        reset: If ``True``, delete and recreate the collection first --
            for starting a full rebuild. If ``False``, open (and create,
            if absent) the collection as-is -- for resuming an interrupted
            ingestion run by adding one more source without wiping what's
            already there.
    """
    persist_dir = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = VoyageAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    if reset:
        vectorstore.delete_collection()
        vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
    return vectorstore
