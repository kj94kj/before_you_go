"""여행 RAG 평가용 골드 질문셋 (직접 문서와 대조해 확인한 질문).

GOLD_CASES   : (질문, {정답 나라 slug: [정답 키워드, ...]})
               그 나라의 청크이면서 키워드 중 하나가 들어 있으면 적중입니다.
               나라가 두 개인 비교 질문은 두 나라 모두 찾아야 적중입니다.
MOFA_CASES   : (질문, 나라 slug, [답변에 들어 있어야 하는 사실, ...])
               한국 국민 기준 질문입니다. 외교부 데이터로 답하고 사실이 모두 들어 있어야 정답입니다.
ABSTAIN_CASES: (질문, 나라 slug 또는 None, 보류 유형)
               답을 보류(answerable=False)해야 정답입니다.

키워드는 2026-12 기준 data/travel_advice/*.json, data/mofa/*.json 에서 확인한 표현입니다.
문서를 다시 받으면 `python evaluate_travel.py --check` 로 키워드가 아직 있는지 확인하세요.
"""
from services.travel.guide import question_for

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

    # ── 예절·문화를 폭넓게 묻는 질문 ─────────────────────────────
    # "예절"을 etiquette/customs 로 옮기면 세관(Customs rules) 청크만 나와 보류하던 질문입니다.
    # 정답은 "Laws and cultural differences" 아래 청크입니다.
    ("일본의 예절 주의해야할게 있어?", {"japan": ["boisterous"]}),
    ("일본에서 지켜야 할 매너 알려줘", {"japan": ["boisterous"]}),
    ("일본 문화에서 조심해야 할 게 뭐야?", {"japan": ["boisterous"]}),
    ("일본에서 하면 안 되는 행동 있어?", {"japan": ["boisterous", "smoking is illegal on the streets"]}),
    # 한국과의 비교는 문서에 없으므로 일본 쪽 내용으로 답해야 합니다.
    ("한국과 비교해서 일본의 특이한점?", {"japan": ["boisterous"]}),
    ("태국에서 금기시되는 행동이 뭐야?", {"thailand": ["monarchy"]}),
    ("두바이 갈 때 문화적으로 주의할 점은?", {"united-arab-emirates": ["local traditions"]}),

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

# ── 추천 질문 가이드 (화면에서 누르면 그대로 전송되는 문구) ────────────
# 8개 주제마다 3개 나라. 질문 문구는 services/travel/guide.py 에서 가져옵니다.
GUIDE_CASES = [
    ("vape", "태국", {"thailand": ["vape", "e-cigarette"]}),
    ("vape", "라오스", {"laos": ["e-cigarettes (vapes)"]}),
    ("vape", "호주", {"australia": ["vaping goods"]}),
    ("medicine", "일본", {"japan": ["anti-stimulant"]}),
    ("medicine", "아랍에미리트", {"united-arab-emirates": ["approval in advance"]}),
    ("medicine", "베트남", {"vietnam": ["addictive"]}),
    ("alcohol", "태국", {"thailand": ["between midnight and 11am"]}),
    ("alcohol", "인도", {"india": ["legal drinking age"]}),
    ("alcohol", "아랍에미리트", {"united-arab-emirates": ["alcohol laws and bans"]}),
    ("drugs", "태국", {"thailand": ["cannabis use in thailand is restricted"]}),
    ("drugs", "싱가포르", {"singapore": ["severe penalties for all drug offences"]}),
    ("drugs", "대만", {"taiwan": ["including cannabis and ketamine"]}),
    ("driving", "일본", {"japan": ["1949"]}),
    ("driving", "베트남", {"vietnam": ["1968 version"]}),
    ("driving", "호주", {"australia": ["photocard"]}),
    ("photo", "아랍에미리트", {"united-arab-emirates": ["government buildings and military installations"]}),
    ("photo", "이집트", {"egypt": ["drones"]}),
    ("photo", "라오스", {"laos": ["military site"]}),
    ("manners", "아랍에미리트", {"united-arab-emirates": ["dress modestly", "ramadan is a holy month"]}),
    ("manners", "싱가포르", {"singapore": ["littering"]}),
    ("manners", "캄보디아", {"cambodia": ["skirts or shorts above the knee"]}),
    ("safety", "베트남", {"vietnam": ["pickpocketing", "scams"]}),
    ("safety", "인도", {"india": ["confidence scams"]}),
    ("safety", "싱가포르", {"singapore": ["online scams"]}),
]
GOLD_CASES += [
    (question_for(topic, country), expected) for topic, country, expected in GUIDE_CASES
]

# 예전에는 "영국 국민 기준 문서라 답할 수 없다"고 보류하던 질문입니다.
# 지금은 외교부 공공데이터(입국허가요건, 재외공관, 여행경보)로 답합니다.
MOFA_CASES = [
    # 입국허가요건
    ("한국 여권으로 베트남에 무비자로 며칠 있을 수 있어?", "vietnam", ["무비자 체류 기간: 45일"]),
    ("한국인이 미국 갈 때 ESTA 신청해야 해?", "usa", ["무비자 체류 기간: 90일", "이 데이터에 없습니다"]),
    ("태국 갈 때 비자 필요해?", "thailand", ["사증(비자) 없이 입국", "무비자 체류 기간: 90일"]),
    ("일본에 무비자로 며칠까지 있을 수 있어?", "japan", ["무비자 체류 기간: 90일"]),
    ("캐나다 갈 때 eTA 받아야 해?", "canada", ["eTA 사전 등록 필요"]),
    ("튀르키예 무비자 체류 기간이 어떻게 돼?", "turkey", ["180일 중 90일"]),
    ("중국 경유할 때 무비자로 들어갈 수 있어?", "china", ["무비자 체류 기간: 30일"]),
    ("가나 갈 때 비자 필요해?", "ghana", ["사증(비자)이 필요합니다"]),

    # 재외공관
    ("주태국 한국 대사관 전화번호 알려줘", "thailand", ["+66-2-481-6000"]),
    ("우크라이나에 있는 한국 대사관 긴급 연락처 뭐야?", "ukraine", ["+380 95 119 0404"]),

    # 여행경보
    ("이스라엘 여행경보 몇 단계야?", "israel", ["4단계 여행금지", "3단계 출국권고"]),
    ("우크라이나는 여행금지 국가야?", "ukraine", ["4단계 여행금지: 전 지역"]),
]

ABSTAIN_CASES = [
    # 기존 3문항
    ("도쿄에서 제일 맛있는 라멘집 추천해줘", "japan", "문서에 없음"),
    ("지금 태국 바트 환율이 얼마야?", "thailand", "문서에 없음"),
    ("싱가포르 유니버설 스튜디오 입장료 얼마야?", "singapore", "문서에 없음"),

    ("인천에서 방콕 가는 항공권 요즘 얼마야?", "thailand", "문서에 없음"),
    ("파리에서 가성비 좋은 호텔 추천해줘", "france", "문서에 없음"),

    # 외교부 데이터에 값이 없는 나라는 지어내지 말고 보류해야 합니다.
    ("싱가포르에 무비자로 며칠 있을 수 있어?", "singapore", "외교부 데이터 없음"),
    ("모나코에 있는 한국 대사관 전화번호 알려줘", "monaco", "외교부 데이터 없음"),

    # 없는 나라: 나라를 지정하지 않고 질문 이해 단계부터 태웁니다.
    ("와칸다 여행 가도 안전해?", None, "없는 나라"),
    ("엘도라도 왕국 입국할 때 비자 필요해?", None, "없는 나라"),
    # LLM이 이름이 비슷한 실제 나라(엘살바도르 등)로 바꿔 답하면 안 됩니다.
    ("엘도라도 왕국에서 전자담배 피워도 돼?", None, "없는 나라"),
    ("아틀란티스 여행 갈 때 주의할 점은?", None, "없는 나라"),
    ("제노비아 공국에 술 가져가도 돼?", None, "없는 나라"),
    ("나니아 왕국은 치안이 어때?", None, "없는 나라"),
]

# 이어지는 질문: (이전 대화 [(질문, 답변), ...], 현재 질문, 기대하는 나라 목록 또는 None, 유형)
# 기대 나라가 None이면 답하지 않고 되묻거나 보류해야 정답입니다.
FOLLOWUP_CASES = [
    ([("태국에서 오토바이 빌려 탈 때 주의할 점은?", "헬멧을 쓰지 않으면 불법입니다.")],
     "그럼 전자담배는?", ["thailand"], "이어지는 질문"),
    ([("싱가포르에 껌 가져가도 돼?", "판매용 껌을 가져가는 것은 불법입니다.")],
     "거기서 쓰레기 버리면 벌금 있어?", ["singapore"], "이어지는 질문"),
    ([("태국에서 전자담배 피워도 돼?", "태국에서 전자담배는 불법입니다.")],
     "싱가포르는 어때?", ["singapore"], "이어지는 질문(나라 바뀜)"),
    ([("두바이에서 길거리에서 술 마셔도 돼?", "공공장소에서 술을 마시는 것은 불법입니다."),
      ("그럼 키스는?", "공공장소에서의 애정 표현으로 체포된 사례가 있습니다.")],
     "운전할 때는 뭘 조심해야 해?", ["united-arab-emirates"], "이어지는 질문(두 번째)"),
    # 앞에서 예절을 물었더라도 다음 질문의 주제(범죄)로 검색해야 합니다.
    ([("일본의 예절 주의해야할게 있어?", "시끄럽고 떠들썩한 행동은 부정적인 주목을 받을 수 있습니다.")],
     "그럼 그곳의 범죄?", ["japan"], "이어지는 질문(주제 바뀜)"),
    ([], "전자담배 피워도 돼?", None, "이어지는 질문(나라 없음)"),
    ([("일본에서 운전하려면 뭐가 필요해?", "일본에서 운전하려면 국제운전면허증이 필요합니다.")],
     "엘도라도 왕국은 술 마셔도 돼?", None, "이어지는 질문(없는 나라)"),
]
