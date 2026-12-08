"""사용법
전체 226개국:      python fetch_travel_advice.py
일부 나라만:       python fetch_travel_advice.py japan thailand singapore
"""
import sys

from services.travel.fetch import download_all


if __name__ == "__main__":
    download_all(only=sys.argv[1:] or None)
