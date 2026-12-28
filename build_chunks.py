"""문단 나누기를 미리 해서 data/travel_chunks.json 에 저장합니다.

서버가 켜질 때마다 나라별 JSON(226개, 16MB)의 HTML을 문단으로 나누면 Render 무료 CPU에서 오래 걸립니다.
배포 빌드 때 한 번만 해 두면, 서버는 켜질 때 만들어진 파일만 읽습니다.
파일이 없거나 JSON이 바뀌었으면 서버가 예전처럼 직접 나누므로, 이 스크립트를 돌리지 않아도 동작은 같습니다.

    python build_chunks.py

OpenAI와 DB는 쓰지 않습니다.
"""
import time

from services.travel import parse


if __name__ == "__main__":
    started = time.perf_counter()
    count = parse.save_chunks()
    print(f"{parse.CHUNKS_FILE}: {count} chunks, {time.perf_counter() - started:.2f}s")
