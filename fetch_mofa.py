"""외교부 공공데이터(data.go.kr) → data/mofa/*.json

.env 의 DATA_GO_KR_KEY 를 씁니다. 공공데이터포털에서 API별로 활용신청이 되어 있어야 합니다.
(입국허가요건, 국가∙지역별 여행경보, 국가·지역별 재외공관 정보)

사용법
python fetch_mofa.py                 # 세 가지 모두
python fetch_mofa.py entry_visa      # 일부만 (entry_visa / travel_alarm / embassy)
"""
import sys

from dotenv import load_dotenv

from services.travel.mofa import DATASETS, MofaApiError, data_file, download


if __name__ == "__main__":
    load_dotenv()

    failed = False
    for topic in sys.argv[1:] or DATASETS:
        try:
            count = download(topic)
        except MofaApiError as error:
            failed = True
            print(f"{topic:13} 실패: {error}")
        else:
            print(f"{topic:13} {count}행 → {data_file(topic)}")

    sys.exit(1 if failed else 0)
