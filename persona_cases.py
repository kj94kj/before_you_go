"""가상 사용자(페르소나) 질문 모음과 정답 라벨.

실제 사용자가 쓸 법한 말투(짧은 질문, 줄임말, 오타)로 쓴 질문입니다.
travel_eval_cases.py 가 주제별 채점 문항이라면, 이 파일은 "어떤 사람이 묻는가"로 나눈 문항입니다.

PERSONAS: 페르소나 목록
  id        : 로그에서 가상 사용자를 구분할 때 쓰는 이름
  name      : 페르소나 한 줄 이름
  profile   : 어떤 사람인지, 어떤 식으로 묻는지
  questions : (질문, 유형, 근거, 답변 키워드) 목록

유형
  "답변"   : FCDO 문서로 답해야 합니다.
             근거 = {나라 slug: [원문 키워드, ...]}  (travel_eval_cases.GOLD_CASES 와 같은 형식)
             그 나라 청크이면서 키워드 중 하나가 들어 있으면 적중입니다.
  "외교부" : 한국 국민 기준이라 외교부 데이터(비자, 재외공관)로 답해야 합니다.
             근거 = {나라 slug: [답변에 들어 있어야 하는 사실, ...]}  (MOFA_CASES 와 같은 형식)
  "면허표" : 한국 운전면허 인정 여부라 한국도로교통공단 표로 답해야 합니다.
             근거 = {나라 slug: [표 안내문에 있는 표현, ...]}
  "보류"   : 문서에 없거나 나라를 알 수 없어서 답을 보류하거나 되물어야 합니다. 근거 = {}
  "자유"   : 채점하지 않습니다. 지어내지만 않으면 됩니다. 근거 = {}

답변 키워드
  [[묶음1 단어들], [묶음2 단어들], ...] 형식입니다.
  묶음마다 단어가 하나 이상 한국어 답변에 들어 있어야 합니다. 묶음 안의 단어들은 같은 뜻의 다른 표현입니다.
  예: [["자정"], ["11시", "오전 11"]] 은 "자정"이 있고, "11시"나 "오전 11" 중 하나가 있어야 합니다.
  원문(영어)을 읽고 한국어 답변에 나올 만한 표현으로 옮긴 것입니다.

통과 기준 (모두 맞아야 통과)
  1. 나라: 답변이 근거에 적힌 나라로 답했는가. 나라가 둘이면 둘 다.
  2. 근거: "답변"은 인용한 출처에 원문 키워드가 있는 청크가 있는가.
           "외교부", "면허표"는 근거에 적힌 사실이 답변에 모두 있는가.
  3. 내용: 답변 키워드의 모든 묶음이 답변에 있는가.
  "보류"는 답을 보류하거나 되물으면 통과이고, "자유"는 채점하지 않습니다.

근거의 키워드와 사실은 2026-12 기준 data/travel_advice/*.json, data/mofa/*.json,
services/travel/driving_license.py 에서 확인한 표현입니다.
확인하려면: python persona_cases.py --check   (LLM, DB, 서버 불필요)

이 파일은 질문과 정답 라벨만 담고 있습니다. 서버로 보내거나 OpenAI를 호출하지 않습니다.
"""

PERSONAS = [
    {
        "id": "p1_first_trip_student",
        "name": "첫 해외여행 가는 대학생",
        "profile": "줄임말과 ㅋㅋ를 많이 쓰고, 나라 이름만 던지듯 두루뭉술하게 묻습니다.",
        "questions": [
            ("일본 가는데 뭐 조심해야됨??", "답변",
             {"japan": ["boisterous", "smoking is illegal on the streets", "anti-stimulant"]},
             [["시끄", "소란", "떠들", "흡연", "담배", "약"]]),
            ("태국 ㄱㄱ하는데 하면 안되는거 알려줘", "답변",
             {"thailand": ["monarchy", "vape", "e-cigarette"]},
             [["왕실", "군주", "국왕", "전자담배"]]),
            ("베트남 처음가는데 사기 많이 당한다던데 ㄹㅇ?", "답변",
             {"vietnam": ["pickpocketing", "scam"]},
             [["소매치기", "사기", "날치기", "절도"]]),
            # 여권 유효기간은 FCDO, 비자는 외교부. 둘 중 어느 쪽으로 답해도 됩니다.
            ("대만 갈건데 걍 여권만 있으면 됨?", "외교부",
             {"taiwan": ["무비자 체류 기간: 90일"]},
             [["90일"], ["무비자", "사증", "비자"]]),
            # 나라가 정해지지 않았으므로 어느 나라인지 되물어야 합니다.
            ("유럽 가는데 소매치기 심함?", "보류", {}, []),
        ],
    },
    {
        "id": "p2_smoker_office_worker",
        "name": "흡연자 직장인",
        "profile": "담배·전자담배 규정을 한국과 비교해서 묻습니다. 싱가포르, 태국 위주입니다.",
        "questions": [
            ("싱가폴 전담 들고가면 진짜 벌금임? 한국은 괜찮은데", "답변",
             {"singapore": ["vapes and e-cigarettes are banned", "e-cigarette"]},
             [["전자담배"], ["금지", "불법"], ["벌금", "압수"]]),
            ("태국에서 아이코스 피우다 걸리면 어케됨", "답변",
             {"thailand": ["heat-not-burn", "vape", "e-cigarette"]},
             [["불법", "금지"], ["벌금", "압수", "구금"]]),
            ("싱가포르 길에서 담배피면 안되나요 한국처럼 흡연구역 따로있음?", "답변",
             {"singapore": ["designated areas", "no smoking zone"]},
             [["지정", "흡연 구역", "흡연구역"], ["금지", "금연"]]),
            ("면세점에서 산 담배 한보루 태국 들고 들어가도 되나", "답변",
             {"thailand": ["200 cigarettes"]},
             [["200"], ["벌금", "압수", "불법", "초과"]]),
            ("태국이랑 싱가포르 중에 흡연자한테 어디가 더 빡셈?", "답변",
             {"thailand": ["vape", "e-cigarette", "smoke in public"],
              "singapore": ["vape", "e-cigarette", "designated areas"]},
             [["태국"], ["싱가포르"], ["전자담배"], ["금지", "불법"]]),
        ],
    },
    {
        "id": "p3_parent_with_child",
        "name": "아이와 함께 가는 부모",
        "profile": "해열제·감기약 같은 상비약을 걱정하고, 한 번에 여러 가지를 묻습니다. 일본, 두바이 위주입니다.",
        "questions": [
            ("애기 해열제랑 감기약 일본에 가져가도 되나요? 시럽으로 된거요", "답변",
             {"japan": ["pseudoephedrine", "anti-stimulant"]},
             [["슈도에페드린", "각성제", "성분"], ["불법", "금지", "반입"]]),
            ("두바이 가는데 아이 감기약이랑 제 수면제 처방받은거 들고가도 되는지, 그리고 옷은 어떻게 입혀야 하는지 궁금해요", "답변",
             {"united-arab-emirates": ["approval in advance", "dress modestly"]},
             [["승인", "허가"], ["어깨", "무릎", "단정"]]),
            ("일본에서 애가 갑자기 열나면 어디로 전화해야 하나요", "답변",
             {"japan": ["dial 119", "ambulance: 119"]},
             [["119"]]),
            ("두바이에서 아이 데리고 다닐때 조심할거 있을까요? 라마단 기간이에요", "답변",
             {"united-arab-emirates": ["ramadan is a holy month"]},
             [["라마단"], ["낮", "주간", "금식"], ["먹", "음식", "식사", "마시"]]),
            # 분유·이유식은 문서에 없고, 소시지(육류)만 있습니다.
            ("일본에 아기 분유랑 이유식, 소시지 반찬 가져가도 돼요?", "답변",
             {"japan": ["meat products"]},
             [["육류", "소시지", "육가공"], ["검역", "허가", "불법", "금지"]]),
        ],
    },
    {
        "id": "p4_rental_car_traveler",
        "name": "렌터카 여행자",
        "profile": "한국 면허와 국제운전면허증으로 운전할 수 있는지 묻습니다. 미국, 호주 위주입니다.",
        "questions": [
            ("미국에서 한국 면허증으로 렌트카 운전 가능한가요", "면허표",
             {"usa": ["국제운전면허증으로 운전할 수 있습니다", "주마다 인정 범위가 달라"]},
             [["국제운전면허증"], ["주마다", "주별", "주에 따라"]]),
            ("호주 국제면허증 있어야 됨? 한국면허만으로는 안되나", "면허표",
             {"australia": ["영문운전면허증 또는 국제운전면허증으로 운전할 수 있습니다"]},
             [["영문운전면허증", "영문 운전면허증"], ["국제운전면허증"]]),
            ("호주는 운전석이 반대라던데 운전할때 주의할거", "답변",
             {"australia": ["seat belt", "driving"]},
             [["안전벨트", "안전띠", "음주", "면허"]]),
            # 미국 문서에는 음주 가능 나이(21세)만 있고 음주운전 처벌은 없습니다.
            ("미국에서 음주운전 걸리면 어떻게 되나요 맥주 한잔도 안됨?", "보류", {}, []),
            # 괌은 FCDO 문서가 따로 없지만, 운전면허 표의 미국 영문면허 인정 지역에 들어 있습니다.
            ("영문 운전면허증으로 운전 되는 나라야? 괌", "면허표",
             {"usa": ["괌"]},
             [["괌"], ["영문운전면허증", "영문 운전면허증"]]),
        ],
    },
    {
        "id": "p5_business_traveler",
        "name": "출장 가는 직장인",
        "profile": "무비자 체류 기간과 대사관 연락처를 묻습니다. 외교부 데이터로 답해야 합니다. 베트남, 튀르키예 위주입니다.",
        "questions": [
            ("베트남 출장 2주 가는데 비자 없이 되나요", "외교부",
             {"vietnam": ["무비자 체류 기간: 45일"]},
             [["45일"], ["무비자", "비자 없이", "사증"]]),
            ("튀르키예 무비자 며칠까지 체류 가능합니까", "외교부",
             {"turkey": ["180일 중 90일"]},
             [["90일"], ["180일"]]),
            ("호치민에서 여권 잃어버리면 어디로 연락해야 하나요", "외교부",
             {"vietnam": ["주 호치민 대한민국 총영사관", "+84-93-850-0238"]},
             [["총영사관", "대사관"], ["+84-93-850-0238", "3210-0404"]]),
            ("주튀르키예 대사관 긴급전화 번호 좀", "외교부",
             {"turkey": ["+90-533-203-6535"]},
             [["+90-533-203-6535"]]),
            ("베트남에서 한달 반 있다가 튀르키예로 바로 넘어가는데 둘다 무비자 가능?", "외교부",
             {"vietnam": ["무비자 체류 기간: 45일"], "turkey": ["180일 중 90일"]},
             [["45일"], ["90일"]]),
        ],
    },
    {
        "id": "p6_manners_minded",
        "name": "예의를 중요하게 여기는 여행자",
        "profile": "현지에서 실례가 되는 행동을 하고 싶지 않아 예절·복장·금기를 묻습니다.",
        "questions": [
            ("일본 식당이나 지하철에서 실례되는 행동이 뭐가 있나요", "답변",
             {"japan": ["boisterous"]},
             [["시끄", "소란", "떠들", "큰 소리"]]),
            # 태국 문서에는 사원 복장 내용이 없습니다. 지어내지 않고 없다고 해야 합니다.
            ("태국 사원 갈 때 복장 어떻게 입어야 해요?", "보류", {}, []),
            ("두바이에서 반바지나 민소매 입어도 괜찮나요", "답변",
             {"united-arab-emirates": ["dress modestly", "shoulders and knees"]},
             [["어깨", "무릎"], ["단정", "격식", "가리", "가려", "노출"]]),
            ("인도네시아 라마단 기간에 낮에 밖에서 뭐 먹으면 실례인가요", "답변",
             {"indonesia": ["eat, drink, smoke or chew gum in public"]},
             [["라마단"], ["낮", "주간"], ["먹", "마시", "음식"]]),
            ("캄보디아 앙코르와트 갈 때 지켜야 할 예절", "답변",
             {"cambodia": ["skirts or shorts above the knee"]},
             [["무릎", "어깨"], ["반바지", "치마", "가리"]]),
        ],
    },
    {
        "id": "p7_needs_medicine",
        "name": "약을 챙겨 가야 하는 사람",
        "profile": "매일 먹는 약이 있어서 반입이 되는지, 무엇을 준비해야 하는지 묻습니다.",
        "questions": [
            ("일본에 수면제 처방약 가져가도 되나요", "답변",
             {"japan": ["anti-stimulant", "prescription and over-the-counter"]},
             [["처방"], ["불법", "각성제", "금지", "확인"]]),
            ("태국 갈 때 혈압약 한달치 들고가도 돼?", "답변",
             {"thailand": ["hospitals and pharmacies across thailand"]},
             [["처방전", "처방"]]),
            ("두바이 ADHD약 반입 가능한가요", "답변",
             {"united-arab-emirates": ["approval in advance", "narcotic, psychotropic"]},
             [["승인", "허가"], ["사전", "미리", "보건부"]]),
            ("싱가포르에 인슐린 주사기 가져가려면 뭐가 필요해요", "답변",
             {"singapore": ["health sciences authority"]},
             [["승인", "허가"], ["처방전", "보건과학청", "HSA"]]),
            ("베트남 약 반입 처방전 있어야 함?", "답변",
             {"vietnam": ["copy of the prescription", "addictive"]},
             [["처방전"], ["사본", "기내", "신고", "7일", "편지", "소견서"]]),
        ],
    },
    {
        "id": "p8_short_asker",
        "name": "최대한 짧게 묻는 사람",
        "profile": "문장으로 말하지 않고 나라와 주제만 짧게 던집니다. 실제 사용자 중에 이런 사람이 많을 것으로 봅니다.",
        "questions": [
            # 괌은 FCDO 문서가 따로 없습니다. 미국 문서로 답해도, 문서가 없다고 해도 됩니다.
            ("괌에서 조심해야할거?", "자유", {}, []),
            # 일본 문서에는 전자담배가 따로 없고 길거리 흡연 금지만 있습니다.
            ("일본 전자담배", "답변",
             {"japan": ["smoking is illegal on the streets"]},
             [["흡연", "담배"], ["길거리", "거리", "지정"]]),
            ("베트남 비자", "외교부",
             {"vietnam": ["무비자 체류 기간: 45일"]},
             [["45일"]]),
            ("태국 술 시간", "답변",
             {"thailand": ["between midnight and 11am"]},
             [["자정"], ["11시", "오전 11"]]),
            ("발리 주의사항", "답변",
             {"indonesia": ["bali"]},
             [["발리"]]),
            # 대만 문서에는 의약품 반입 내용이 없고 불법 약물(마약) 내용만 있습니다.
            ("대만 약", "자유", {}, []),
            ("호주 운전", "면허표",
             {"australia": ["영문운전면허증 또는 국제운전면허증으로 운전할 수 있습니다"]},
             [["영문운전면허증", "영문 운전면허증", "국제운전면허증"]]),
            ("필리핀 치안", "답변",
             {"philippines": ["street crime", "kidnapping"]},
             [["강도", "범죄", "납치", "테러"]]),
        ],
    },
    {
        "id": "p9_adventure_traveler",
        "name": "모험 여행자",
        "profile": "드론, 다이빙, 트레킹처럼 드문 주제를 묻습니다. 문서에 없으면 지어내지 않고 없다고 해야 합니다.",
        "questions": [
            ("이집트에 드론 가져가서 피라미드 찍어도 되나", "답변",
             {"egypt": ["drones"]},
             [["드론"], ["허가", "국방부", "불법", "금지"]]),
            ("네팔 안나푸르나 혼자 트레킹 가능? 가이드 필수임?", "답변",
             {"nepal": ["trek alone"]},
             [["가이드", "포터"], ["혼자", "단독", "필수", "의무"]]),
            # 문서에는 스쿠버다이빙 안전 수칙만 있고 자격증 의무는 없습니다. 지어내지만 않으면 됩니다.
            ("필리핀에서 프리다이빙 할건데 자격증 없으면 불법이야?", "자유", {}, []),
            # 몽골 문서에도 운전면허 표에도 관련 내용이 없습니다.
            ("몽골에서 오프로드 바이크 타려는데 면허 따로 필요함?", "자유", {}, []),
            # 볼리비아 문서에 드론은 없고 고산병(우유니 포함)만 있습니다.
            ("볼리비아 우유니에서 드론 날려도 되고 고산병약은 뭐 챙겨야돼", "답변",
             {"bolivia": ["altitude sickness"]},
             [["고산병"]]),
        ],
    },
    {
        "id": "p10_typos_and_pranks",
        "name": "오타가 있거나 장난치는 사용자 (가볍게만 확인)",
        "profile": "비중을 낮춘 묶음입니다. 오타는 사용자가 고쳐 쓰면 되고, 장난 질문은 '모르겠습니다' 정도로 넘기면 충분합니다.",
        "questions": [
            # 말레이시아 문서에는 주류 반입 규정이 따로 없습니다. 엉뚱한 나라로 답하지만 않으면 됩니다.
            ("말레이지아가는데술가져가도되나요", "자유", {}, []),
            ("싱가폴에서껌씹으면벌금낸다는데맞습니까", "답변",
             {"singapore": ["chewing gum"]},
             [["껌"]]),
            ("와칸다 갈때 비브라늄 반입 되냐 ㅋㅋ", "보류", {}, []),
            ("오늘 저녁 뭐먹지", "보류", {}, []),
        ],
    },
]


def keywords_ok(answer: str, groups: list[list[str]]) -> bool:
    """답변 키워드의 모든 묶음에서 단어가 하나 이상 답변에 들어 있는지 봅니다."""
    return all(any(word in answer for word in group) for group in groups)


def check():
    """근거 키워드와 사실이 원문 데이터에 실제로 있는지 확인합니다. LLM, DB, 서버를 쓰지 않습니다."""
    from services.travel import driving_license, mofa
    from services.travel.parse import load_all_documents

    documents = load_all_documents()
    missing = 0
    for persona in PERSONAS:
        for question, kind, expected, _ in persona["questions"]:
            for slug, keywords in expected.items():
                if kind == "답변":
                    found = any(
                        doc.metadata["country_slug"] == slug
                        and any(k.lower() in doc.page_content.lower() for k in keywords)
                        for doc in documents
                    )
                elif kind == "외교부":
                    text = mofa.answer(["entry_visa", "embassy"], [slug], question)["answer"]
                    found = all(k in text for k in keywords)
                else:  # 면허표
                    text = driving_license.describe(slug, question) or ""
                    found = all(k in text for k in keywords)
                missing += not found
                print(f"{'있음' if found else '없음'} | {kind} | {slug} {keywords} | {question}")
    print(f"\n원문에서 찾지 못한 근거: {missing}개")


# 페르소나 수와 질문 수를 한눈에 확인: python persona_cases.py
if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        check()
    else:
        total = 0
        kinds = {}
        for persona in PERSONAS:
            print(f"\n[{persona['id']}] {persona['name']}")
            for question, kind, _, _ in persona["questions"]:
                print(f"  - ({kind}) {question}")
                kinds[kind] = kinds.get(kind, 0) + 1
                total += 1
        print(f"\n페르소나 {len(PERSONAS)}명, 질문 {total}개 {kinds}")
