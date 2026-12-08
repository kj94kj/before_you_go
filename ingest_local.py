from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.rag.local_store import get_local_store


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

store = get_local_store()

for path in Path("documents").glob("*.txt"):
    document = Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"source": path.name},
    )

    chunks = splitter.split_documents([document])

    for chunk in chunks:
        chunk.metadata["chunk_id"] = str(uuid4())

    store.add_documents(
        chunks,
        ids=[chunk.metadata["chunk_id"] for chunk in chunks],
    )

    print(path.name, "적재 청크:", len(chunks))