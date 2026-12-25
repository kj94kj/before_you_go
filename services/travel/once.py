"""값을 한 번만 만들어 두는 함수용 장식자.

functools.lru_cache 는 결과를 기억하지만, 값이 아직 만들어지는 중에 다른 스레드가 같은 함수를 부르면
양쪽이 각각 처음부터 만듭니다. 서버 시작 때의 준비(warmup.py)와 첫 질문이 겹치면 문서 226개를 두 번 읽게 됩니다.
여기서는 먼저 온 쪽이 만드는 동안 나중에 온 쪽은 기다렸다가 같은 값을 받습니다.
"""
import threading
from functools import wraps


def once(function):
    """인자가 없는 함수의 결과를 한 번만 만듭니다. 실패하면 기억하지 않고 다음 호출에서 다시 시도합니다."""
    lock = threading.Lock()
    values = []

    @wraps(function)
    def wrapper():
        if values:
            return values[0]
        with lock:
            if not values:
                values.append(function())
            return values[0]

    wrapper.cache_clear = values.clear
    return wrapper
