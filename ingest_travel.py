"""data/travel_advice/*.json → travel_advice 테이블 적재.

chunk_id를 (URL, 소제목, 순번)으로 만든 uuid5라서
다시 실행해도 같은 청크는 덮어쓰기만 하고 중복으로 쌓이지 않습니다.

사용법
python ingest_travel.py --init          # 테이블 생성(처음 한 번)
python ingest_travel.py                 # 전체 적재
python ingest_travel.py japan thailand  # 일부 나라만
python ingest_travel.py --hnsw          # 적재 후 HNSW 인덱스 생성
"""
import json
import sys

from services.travel.parse import load_country_files, parse_country
from services.travel.store import create_hnsw_index, get_travel_store, init_table


BATCH_SIZE = 200


def ingest(only: list[str] | None):
    store = get_travel_store()
    total = 0

    for path in load_country_files(only):
        data = json.loads(path.read_text(encoding="utf-8"))
        documents = parse_country(data)

        for start in range(0, len(documents), BATCH_SIZE):
            batch = documents[start:start + BATCH_SIZE]
            store.add_documents(batch, ids=[doc.metadata["chunk_id"] for doc in batch])

        total += len(documents)
        print(f"{path.stem:35} 청크 {len(documents)}")

    print("총 청크:", total)


if __name__ == "__main__":
    args = sys.argv[1:]

    if "--init" in args:
        init_table()
        print("travel_advice 테이블 생성 완료")
    elif "--hnsw" in args:
        create_hnsw_index()
        print("HNSW 인덱스 생성 완료")
    else:
        ingest(args or None)
