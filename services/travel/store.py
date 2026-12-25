"""여행 권고 전용 pgvector 테이블.

기존 rag_documents와 섞이지 않도록 테이블을 따로 두고,
국가 필터를 SQL WHERE로 걸 수 있게 country_slug, part를 컬럼으로 뺍니다.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_postgres.v2.indexes import HNSWIndex

from services.travel.once import once


load_dotenv()

TABLE_NAME = "travel_advice"
METADATA_COLUMNS = ["country_slug", "part"]


@lru_cache(maxsize=1)
def get_embeddings():
    # text-embedding-3-small은 다국어 모델이라 한국어 질문 → 영어 문서도 어느 정도 맞춰 줍니다.
    # 다만 검색 전에 질문을 영어로 바꿔서 BM25까지 쓸 수 있게 합니다(retrieval.py 참고).
    return OpenAIEmbeddings(model="text-embedding-3-small")


@lru_cache(maxsize=1)
def get_engine():
    return PGEngine.from_connection_string(url=os.environ["RAG_DATABASE_URL"])


def init_table(overwrite: bool = False):
    get_engine().init_vectorstore_table(
        table_name=TABLE_NAME,
        vector_size=1536,
        metadata_columns=[Column(name, "TEXT") for name in METADATA_COLUMNS],
        overwrite_existing=overwrite,
    )


# 서버 시작 때의 준비(warmup.py)와 첫 질문이 겹쳐도 한 번만 연결합니다.
@once
def get_travel_store():
    return PGVectorStore.create_sync(
        engine=get_engine(),
        table_name=TABLE_NAME,
        embedding_service=get_embeddings(),
        metadata_columns=METADATA_COLUMNS,
    )


def create_hnsw_index():
    get_travel_store().apply_vector_index(
        HNSWIndex(name="travel_advice_embedding_hnsw", m=16, ef_construction=64)
    )
