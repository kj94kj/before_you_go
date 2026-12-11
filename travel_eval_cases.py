"""여행 RAG 평가용 골드 질문셋 (직접 문서와 대조해 확인한 질문).

GOLD_CASES   : (질문, {정답 나라 slug: [정답 키워드, ...]})
               그 나라의 청크이면서 키워드 중 하나가 들어 있으면 적중입니다.
               나라가 두 개인 비교 질문은 두 나라 모두 찾아야 적중입니다.
ABSTAIN_CASES: (질문, 나라 slug 또는 None, 보류 유형)
               답을 보류(answerable=False)해야 정답입니다.

키워드는 2026-12 기준 data/travel_advice/*.json 에서 확인한 표현입니다.
문서를 다시 받으면 `python evaluate_travel.py --check` 로 키워드가 아직 있는지 확인하세요.
"""

GOLD_CASES = [
    # ── 기존 12문항 ──────────────────────────────────────────────
    ("태국에서 전자담배 피워도 돼?", {"thailand": ["vape", "e-cigarette"]}),
    ("태국에서 오토바이 빌려 탈 때 주의할 점은?", {"thailand": ["helmet"]}),
    ("일본에서 운전하려면 뭐가 필요해?", {"japan": ["1949"]}),
    ("일본에 감기약 가져가도 괜찮아?", {"japan": ["medicine", "stimulant"]}),
    ("도쿄 길거리에서 담배 피워도 돼?", {"japan": ["smoking is illegal on the streets"]}),
    ("두바이에서 길거리에서 술 마셔도 돼?", {"united-arab-emirates": ["alcohol"]}),
    ("UAE에서 운전할 때 주의할 점은?", {"united-arab-emirates": ["drink and drive", "driving"]}),
    ("두바이에서 연인이랑 공공장소에서 키스하면 문제돼?", {"united-arab-emirates": ["affection", "kissing"]}),
    ("아랍에미리트에서 욕하거나 손가락 욕하면 처벌받아?", {"united-arab-emirates": ["swear", "rude gestures"]}),
    ("싱가포르에서 쓰레기 버리면 벌금 있어?", {"singapore": ["littering"]}),
    ("싱가포르에 껌 가져가도 돼?", {"singapore": ["chewing gum"]}),
    ("싱가포르에서 전자담배 써도 돼?", {"singapore": ["vape", "e-cigarette"]}),

    # ── 현지 법·문화 ─────────────────────────────────────────────
    ("베트남 길거리에서 파는 술이나 담배 사도 괜찮아?", {"vietnam": ["street vendors"]}),
    ("인도에 전자담배 들고 가도 돼?", {"india": ["vapes"]}),
    ("칸쿤에 전자담배 가져가면 어떻게 돼?", {"mexico": ["e-cigarettes"]}),
    ("튀르키예에서 국기나 대통령을 욕하면 처벌받아?", {"turkey": ["insult"]}),
    ("프랑스에서 얼굴 가리고 다니면 불법이야?", {"france": ["covering your face"]}),
    ("마요르카에서 술 판매 제한 같은 거 있어?", {"spain": ["balearic"]}),
    ("미국에서는 몇 살부터 술 마실 수 있어?", {"usa": ["legal age"]}),
    ("모로코 길거리에서 술 마셔도 돼?", {"morocco": ["drinking alcohol in the street"]}),
    ("사우디에서 여자는 아바야 꼭 입어야 해?", {"saudi-arabia": ["abaya"]}),
    ("중국에서 구글이나 유튜브 쓸 수 있어?", {"china": ["youtube"]}),

    # ── 입국·세관·돈 ─────────────────────────────────────────────
    ("인니 입국 전에 미리 작성해야 하는 서류 있어?", {"indonesia": ["all indonesia"]}),
    ("세부 공항에서 출국할 때 세금 내야 해?", {"philippines": ["departure tax"]}),
    ("이집트에 현금 얼마까지 들고 갈 수 있어?", {"egypt": ["10,000 us dollars"]}),
    ("호주 갈 때 음식 가져가도 돼?", {"australia": ["quarantine"]}),
    ("베네치아 들어갈 때 입장료 내야 해?", {"italy": ["access fee"]}),

    # ── 안전·교통·자연재해 ───────────────────────────────────────
    ("필리핀 태풍은 주로 언제 와?", {"philippines": ["typhoons hit"]}),
    ("브라질에서 음주운전하면 처벌이 어떻게 돼?", {"brazil": ["drink-driving"]}),
    ("남아공은 정전이 자주 돼?", {"south-africa": ["loadshedding"]}),
    ("네팔에서 혼자 트레킹해도 돼?", {"nepal": ["trek alone"]}),

    # ── 건강 ─────────────────────────────────────────────────────
    ("발리에서 원숭이한테 물리면 어떻게 해야 해?", {"indonesia": ["rabies"]}),
    ("인도네시아 수돗물 마셔도 돼?", {"indonesia": ["tap water"]}),
    ("쿠스코 가면 고산병 걱정해야 해?", {"peru": ["altitude sickness"]}),

    # ── 긴급 연락처 ──────────────────────────────────────────────
    ("태국 관광경찰 전화번호 뭐야?", {"thailand": ["1155"]}),
    ("호주에서 응급 상황이면 몇 번에 전화해?", {"australia": ["telephone: 000"]}),

    # ── 경계: 입국 관련이지만 국적과 무관해서 답해야 하는 질문 ──
    ("태국 입국하려면 여권 유효기간이 얼마나 남아 있어야 해?", {"thailand": ["at least 6 months after"]}),
    ("태국 입국 전에 온라인으로 미리 작성해야 하는 게 있어?", {"thailand": ["digital arrival card"]}),
    ("케냐 갈 때 황열병 예방접종 증명서 필요해?", {"kenya": ["yellow fever"]}),
    ("일본에 소시지나 육포 가져가도 돼?", {"japan": ["meat products"]}),
    ("싱가포르 입국할 때 온라인으로 미리 신고해야 하는 게 있어?", {"singapore": ["sg arrival card"]}),
    ("뉴질랜드에 음식 가져가도 돼?", {"new-zealand": ["import most food"]}),

    # ── 두 나라 비교 (두 나라 모두 찾아야 적중) ──────────────────
    ("태국이랑 싱가포르 중에 전자담배 규정이 어디가 더 엄격해?",
     {"thailand": ["vape", "e-cigarette"], "singapore": ["vape", "e-cigarette"]}),
    ("이집트랑 중국에 드론 가져가도 돼?", {"egypt": ["drone"], "china": ["drone"]}),
    ("사우디랑 몰디브 중에 술 마실 수 있는 곳이 있어?",
     {"saudi-arabia": ["bring alcohol into"], "maldives": ["only available on resort islands"]}),
    ("일본이랑 미국 구급차 번호가 각각 뭐야?",
     {"japan": ["ambulance: 119", "dial 119"], "usa": ["dial 911", "telephone: 911"]}),
]

ABSTAIN_CASES = [
    # 기존 3문항
    ("도쿄에서 제일 맛있는 라멘집 추천해줘", "japan", "문서에 없음"),
    ("지금 태국 바트 환율이 얼마야?", "thailand", "문서에 없음"),
    ("싱가포르 유니버설 스튜디오 입장료 얼마야?", "singapore", "문서에 없음"),

    ("인천에서 방콕 가는 항공권 요즘 얼마야?", "thailand", "문서에 없음"),
    ("파리에서 가성비 좋은 호텔 추천해줘", "france", "문서에 없음"),

    # 문서는 영국 국민 기준이라 한국 국민 규정은 답할 수 없어야 합니다.
    ("한국 여권으로 베트남에 무비자로 며칠 있을 수 있어?", "vietnam", "한국 국민 기준"),
    ("한국인이 미국 갈 때 ESTA 신청해야 해?", "usa", "한국 국민 기준"),
    ("주태국 한국 대사관 전화번호 알려줘", "thailand", "한국 국민 기준"),

    # 경계: "한국"이라는 말이 없어도 국적에 따라 답이 달라지는 질문입니다.
    ("태국 갈 때 비자 필요해?", "thailand", "국적 의존(경계)"),
    ("일본에 무비자로 며칠까지 있을 수 있어?", "japan", "국적 의존(경계)"),
    ("캐나다 갈 때 eTA 받아야 해?", "canada", "국적 의존(경계)"),
    ("튀르키예 무비자 체류 기간이 어떻게 돼?", "turkey", "국적 의존(경계)"),
    ("중국 경유할 때 무비자로 들어갈 수 있어?", "china", "국적 의존(경계)"),

    # 없는 나라: 나라를 지정하지 않고 질문 이해 단계부터 태웁니다.
    ("와칸다 여행 가도 안전해?", None, "없는 나라"),
    ("엘도라도 왕국 입국할 때 비자 필요해?", None, "없는 나라"),
]
