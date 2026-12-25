"""임시 측정용. 새 프로세스에서 준비 단계별 시간과 메모리를 잽니다. OpenAI는 부르지 않습니다."""
import time, sys
t0 = time.perf_counter()
from dotenv import load_dotenv
load_dotenv()
from services.travel import warmup, retrieval, parse
print(f"import={time.perf_counter()-t0:.2f}s")
print("warmup", {k: round(v, 2) for k, v in warmup.run().items()})
docs = parse.load_all_documents()
print("chunks", len(docs))
t = time.perf_counter(); retrieval.get_bm25("japan"); print(f"bm25 japan={time.perf_counter()-t:.3f}s")
t = time.perf_counter(); retrieval.get_bm25("thailand"); print(f"bm25 thailand={time.perf_counter()-t:.3f}s")
try:
    import psutil, os
    print("rss_mb", round(psutil.Process(os.getpid()).memory_info().rss / 1e6))
except ImportError:
    print("psutil 없음")
