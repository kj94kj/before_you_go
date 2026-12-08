import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGEngine, PGVectorStore


load_dotenv()

TABLE_NAME = "rag_documents_local_minilm"
EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


@lru_cache(maxsize=1)
def get_local_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_engine():
    return PGEngine.from_connection_string(
        url=os.environ["RAG_DATABASE_URL"]
    )


def init_local_db():
    embeddings = get_local_embeddings()
    dimension = len(embeddings.embed_query("벡터 차원 확인"))

    print("로컬 임베딩 차원:", dimension)

    get_engine().init_vectorstore_table(
        table_name=TABLE_NAME,
        vector_size=dimension,
    )


@lru_cache(maxsize=1)
def get_local_store():
    return PGVectorStore.create_sync(
        engine=get_engine(),
        table_name=TABLE_NAME,
        embedding_service=get_local_embeddings(),
    )


if __name__ == "__main__":
    init_local_db()