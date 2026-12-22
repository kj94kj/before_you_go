"""대한민국 외교부 공공데이터(data.go.kr) — 한국 국민 기준 입국허가요건, 여행경보, 재외공관.

FCDO 문서는 영국 국민 기준이라 비자·무비자 체류 기간, 한국 대사관 연락처,
한국 정부의 여행경보는 답할 수 없습니다. 그 부분만 외교부 데이터로 답합니다.

나라마다 몇 줄짜리 표 데이터라서 벡터 검색을 쓰지 않습니다.
한 번 받아 JSON으로 저장해 두고 나라 코드(ISO2)로 바로 찾습니다.
답변 문장도 LLM 없이 데이터 값을 그대로 옮겨 만듭니다(숫자를 바꿔 말할 여지를 없앰).
"""
import html
import json
import os
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

import httpx


API_BASE = "http://apis.data.go.kr/1262000"
KEY_ENV = "DATA_GO_KR_KEY"
DATA_DIR = Path("data/mofa")

# 주제 → (API 경로, 출처 이름). 공공데이터포털에서 API마다 따로 활용신청해야 합니다.
DATASETS = {
    "entry_visa": ("/EntranceVisaService2/getEntranceVisaList2", "대한민국 외교부 입국허가요건"),
    "travel_alarm": ("/TravelAlarmService2/getTravelAlarmList2", "대한민국 외교부 여행경보"),
    "embassy": ("/EmbassyService2/getEmbassyList2", "대한민국 외교부 재외공관 정보"),
}
TOPIC_LABELS = {"entry_visa": "입국허가요건", "travel_alarm": "여행경보", "embassy": "재외공관"}

SOURCE_URL = "https://www.0404.go.kr"
CALL_CENTER = "+82-2-3210-0404"
LICENSE_NOTICE = "출처: 대한민국 외교부 (공공데이터포털 data.go.kr)"

CHECK_AGAIN = (
    "규정과 경보는 예고 없이 바뀔 수 있으니 출국 전에 외교부 해외안전여행"
    f"({SOURCE_URL})에서 다시 확인하세요."
)
NO_DATA = (
    "외교부 {label} 데이터에 해당 정보가 없는 나라입니다: {names}. "
    f"외교부 해외안전여행({SOURCE_URL})에서 확인해 주세요."
)
ALARM_LEVELS = {"1": "1단계 여행유의", "2": "2단계 여행자제", "3": "3단계 출국권고", "4": "4단계 여행금지"}

# GOV.UK slug → ISO 3166-1 alpha-2. 외교부 API는 나라를 ISO2 코드로 구분합니다.
# cook-islands-tokelau-and-niue 는 세 지역이 한 문서라 하나로 정할 수 없어 뺐습니다.
SLUG_TO_ISO2 = dict(pair.split("=") for pair in """
afghanistan=AF albania=AL algeria=DZ andorra=AD angola=AO anguilla=AI
antarctica-british-antarctic-territory=AQ antigua-and-barbuda=AG argentina=AR armenia=AM
aruba=AW australia=AU austria=AT azerbaijan=AZ bahrain=BH bangladesh=BD barbados=BB
belarus=BY belgium=BE belize=BZ benin=BJ bermuda=BM bhutan=BT bolivia=BO
bonaire-sint-eustatius-saba=BQ bosnia-and-herzegovina=BA botswana=BW brazil=BR
british-indian-ocean-territory=IO british-virgin-islands=VG brunei=BN bulgaria=BG
burkina-faso=BF burundi=BI cambodia=KH cameroon=CM canada=CA cape-verde=CV
cayman-islands=KY central-african-republic=CF chad=TD chile=CL china=CN colombia=CO
comoros=KM congo=CG costa-rica=CR cote-d-ivoire=CI croatia=HR cuba=CU curacao=CW
cyprus=CY czechia=CZ democratic-republic-of-the-congo=CD denmark=DK djibouti=DJ
dominica=DM dominican-republic=DO ecuador=EC egypt=EG el-salvador=SV
equatorial-guinea=GQ eritrea=ER estonia=EE eswatini=SZ ethiopia=ET falkland-islands=FK
federated-states-of-micronesia=FM fiji=FJ finland=FI france=FR french-guiana=GF
french-polynesia=PF gabon=GA georgia=GE germany=DE ghana=GH gibraltar=GI greece=GR
grenada=GD guadeloupe=GP guatemala=GT guinea=GN guinea-bissau=GW guyana=GY haiti=HT
honduras=HN hong-kong=HK hungary=HU iceland=IS india=IN indonesia=ID iran=IR iraq=IQ
ireland=IE israel=IL italy=IT jamaica=JM japan=JP jordan=JO kazakhstan=KZ kenya=KE
kiribati=KI kosovo=XK kuwait=KW kyrgyzstan=KG laos=LA latvia=LV lebanon=LB lesotho=LS
liberia=LR libya=LY liechtenstein=LI lithuania=LT luxembourg=LU macao=MO madagascar=MG
malawi=MW malaysia=MY maldives=MV mali=ML malta=MT marshall-islands=MH martinique=MQ
mauritania=MR mauritius=MU mayotte=YT mexico=MX moldova=MD monaco=MC mongolia=MN
montenegro=ME montserrat=MS morocco=MA mozambique=MZ myanmar=MM namibia=NA naoero=NR
nepal=NP netherlands=NL new-caledonia=NC new-zealand=NZ nicaragua=NI niger=NE nigeria=NG
north-korea=KP north-macedonia=MK norway=NO oman=OM pakistan=PK palau=PW palestine=PS
panama=PA papua-new-guinea=PG paraguay=PY peru=PE philippines=PH pitcairn-island=PN
poland=PL portugal=PT qatar=QA reunion=RE romania=RO russia=RU rwanda=RW samoa=WS
san-marino=SM sao-tome-and-principe=ST saudi-arabia=SA senegal=SN serbia=RS
seychelles=SC sierra-leone=SL singapore=SG sint-maarten=SX slovakia=SK slovenia=SI
solomon-islands=SB somalia=SO south-africa=ZA
south-georgia-and-south-sandwich-islands=GS south-korea=KR south-sudan=SS spain=ES
sri-lanka=LK st-helena-ascension-and-tristan-da-cunha=SH st-kitts-and-nevis=KN
st-lucia=LC st-martin-and-st-barthelemy=MF st-pierre-and-miquelon=PM
st-vincent-and-the-grenadines=VC sudan=SD suriname=SR sweden=SE switzerland=CH syria=SY
taiwan=TW tajikistan=TJ tanzania=TZ thailand=TH the-bahamas=BS the-gambia=GM
timor-leste=TL togo=TG tonga=TO trinidad-and-tobago=TT tunisia=TN turkey=TR
turkmenistan=TM turks-and-caicos-islands=TC tuvalu=TV uganda=UG ukraine=UA
united-arab-emirates=AE uruguay=UY usa=US uzbekistan=UZ vanuatu=VU venezuela=VE
vietnam=VN wallis-and-futuna=WF western-sahara=EH yemen=YE zambia=ZM zimbabwe=ZW
""".split())

PASSPORT_MARKERS = ("외교관여권 소지자", "관용여권 소지자", "일반여권 소지자")
E_PERMIT_WORDS = re.compile(r"(?<![a-z])(esta|eta)(?![a-z])|전자여행허가|전자 여행 허가", re.IGNORECASE)
TRANSIT_WORDS = re.compile(r"경유|환승|트랜짓")


class MofaApiError(RuntimeError):
    """외교부 API가 정상 응답을 주지 않았을 때. 메시지에 서비스키는 넣지 않습니다."""


def fetch_all(path: str, page_size: int = 500) -> list[dict]:
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise MofaApiError(f".env에 {KEY_ENV}가 없습니다.")

    items: list[dict] = []
    page = 1

    with httpx.Client(timeout=60) as client:
        while True:
            try:
                response = client.get(
                    f"{API_BASE}{path}",
                    params={
                        "serviceKey": key,
                        "returnType": "JSON",
                        "numOfRows": page_size,
                        "pageNo": page,
                    },
                )
            except httpx.HTTPError as error:
                # httpx 예외 메시지에는 서비스키가 든 URL이 들어가므로 종류만 알립니다.
                raise MofaApiError(f"{path} 호출 실패: {type(error).__name__}") from None

            try:
                body = response.json()["response"]["body"]
            except (ValueError, KeyError):
                # 활용신청이 안 된 키는 403과 함께 SERVICE_KEY_IS_NOT_REGISTERED_ERROR 를 돌려줍니다.
                detail = " ".join(response.text.replace(key, "<KEY>").split())[:300]
                raise MofaApiError(f"{path} 오류 응답({response.status_code}): {detail}") from None

            page_items = (body.get("items") or {}).get("item") or []
            items.extend(page_items)

            if not page_items or len(items) >= body.get("totalCount", 0):
                return items
            page += 1


def data_file(topic: str) -> Path:
    return DATA_DIR / f"{topic}.json"


def download(topic: str) -> int:
    path, _ = DATASETS[topic]
    items = fetch_all(path)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data_file(topic).write_text(
        json.dumps(
            {"fetched_at": date.today().isoformat(), "items": items},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    load.cache_clear()
    return len(items)


@lru_cache(maxsize=None)
def load(topic: str) -> tuple[str, dict[str, list[dict]]]:
    """(받은 날짜, {ISO2: [행, ...]}). 파일이 없으면 빈 사전입니다."""
    file = data_file(topic)
    if not file.exists():
        return "", {}

    data = json.loads(file.read_text(encoding="utf-8"))
    by_country: dict[str, list[dict]] = {}
    for item in data["items"]:
        by_country.setdefault(item.get("country_iso_alp2") or "", []).append(item)
    return data["fetched_at"], by_country


def clean(text: str | None) -> str:
    # 원본에는 줄바꿈이 글자 그대로 "\\n"으로 들어 있고, HTML 엔티티와 깨진 태그 조각(/p>)도 섞여 있습니다.
    text = html.unescape(text or "").replace("\\n", "\n").replace("/p>", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def general_passport_part(text: str | None) -> str:
    """'외교관여권 소지자 : … 관용여권 소지자 : … 일반여권 소지자 : …'에서 일반여권 부분만 꺼냅니다.

    여권 종류 표시가 아예 없으면 모든 여권에 해당하는 글이므로 그대로 돌려줍니다.
    """
    text = clean(text)
    if "일반여권 소지자" in text:
        part = text.split("일반여권 소지자", 1)[1]
        return re.sub(r"\s*\n\s*", " ", part.lstrip(" :\n")).strip()
    if any(marker in text for marker in PASSPORT_MARKERS):
        return ""
    return re.sub(r"\s*\n\s*", " ", text)


def describe_entry_visa(rows: list[dict], question: str = "") -> str | None:
    """입국허가요건 행을 한국어 문단으로 바꿉니다. 일반여권 정보가 비어 있으면 None.

    gnrl_pspt_visa_yn 은 모든 행이 Y라서 쓸 수 없습니다.
    gnrl_pspt_visa_cn 이 실제 값입니다: "90일"(무비자 기간), "X…"(무비자 불가), "-"·빈칸(정보 없음).
    """
    row = rows[0]
    stay = clean(row.get("gnrl_pspt_visa_cn"))
    if stay in ("", "-"):
        return None

    name = row["country_nm"]
    basis = general_passport_part(row.get("nvisa_entry_evdc_cn"))
    remark = general_passport_part(row.get("remark"))

    if stay.upper().startswith("X"):
        lines = [f"{name}: 한국 일반여권 소지자는 무비자 입국 대상이 아니어서 사증(비자)이 필요합니다."]
        note = stay[1:].strip()
        if note:
            lines.append(f"참고: {note}")
    else:
        lines = [
            f"{name}: 한국 일반여권 소지자는 사증(비자) 없이 입국할 수 있습니다.",
            f"무비자 체류 기간: {stay}",
        ]
        if basis:
            lines.append(f"무비자 근거: {basis}")

    if remark:
        lines.append(f"비고: {remark}")

    # 데이터에 없는 내용을 물었으면 없다고 밝힙니다(미국 ESTA는 데이터에 없음).
    row_text = f"{stay} {remark}"
    if E_PERMIT_WORDS.search(question) and not E_PERMIT_WORDS.search(row_text):
        lines.append("전자여행허가(ESTA·eTA 등)가 필요한지는 이 데이터에 없습니다.")
    if TRANSIT_WORDS.search(question) and not TRANSIT_WORDS.search(row_text):
        lines.append("경유(환승) 전용 무비자 규정은 이 데이터에 없습니다. 위 내용은 일반 입국 기준입니다.")

    return "\n".join(lines)


def describe_travel_alarm(rows: list[dict], question: str = "") -> str | None:
    """여행경보 행(나라 하나에 지역별로 여러 줄)을 높은 단계부터 적습니다."""
    lines = [f"{rows[0]['country_nm']} 여행경보 (대한민국 외교부 기준)"]
    for row in sorted(rows, key=lambda row: row.get("alarm_lvl") or "", reverse=True):
        level = ALARM_LEVELS.get(row.get("alarm_lvl"))
        if level:
            lines.append(f"- {level}: {clean(row.get('remark')) or row.get('region_ty') or ''}")

    if len(lines) == 1:
        return None
    # 영국 FCDO 권고와 섞지 않습니다. 기준이 다른 두 나라 정부의 판단이라 어느 쪽인지 밝힙니다.
    lines.append("한국 정부의 경보 단계이며, 영국 FCDO 권고와는 기준과 대상 지역이 다를 수 있습니다.")
    return "\n".join(lines)


def describe_embassy(rows: list[dict], question: str = "") -> str | None:
    """재외공관 행을 공관별 연락처 목록으로 적습니다. 대사관을 먼저 둡니다."""
    seen = set()
    blocks = []
    for row in sorted(rows, key=lambda row: row.get("embassy_ty_cd_nm") != "대사관"):
        name = clean(row.get("embassy_kor_nm"))
        if not name or name in seen:
            continue
        seen.add(name)

        lines = [name]
        for label, field in (("대표 전화", "tel_no"), ("긴급 전화", "urgency_tel_no"), ("주소", "emblgbd_addr")):
            value = clean(row.get(field))
            if value:
                lines.append(f"- {label}: {value}")
        blocks.append("\n".join(lines))

    if not blocks:
        return None
    blocks.append(f"외교부 영사콜센터(24시간): {CALL_CENTER}")
    return "\n\n".join(blocks)


# 공관 코드(embassy_cd)로 만드는 공관 홈페이지 주소 (예: mn → 주몽골 대한민국 대사관)
EMBASSY_SITE = "https://overseas.mofa.go.kr/{code}-ko/index.do"


def embassy_contact(slug: str) -> str | None:
    """그 나라에 있는 한국 공관 한 곳의 이름, 전화, 홈페이지를 한 줄로. 대사관이 먼저이고, 공관이 없으면 None."""
    rows = load("embassy")[1].get(SLUG_TO_ISO2.get(slug, ""))
    if not rows:
        return None
    row = min(rows, key=lambda row: row.get("embassy_ty_cd_nm") != "대사관")
    phone = clean(row.get("tel_no"))
    details = [f"전화 {phone}"] if phone else []
    details.append(EMBASSY_SITE.format(code=row["embassy_cd"]))
    return f"{clean(row['embassy_kor_nm'])}({', '.join(details)})"


def embassy_documents(country_slugs: list[str]) -> list:
    """나라마다 한국 공관 연락처를 참고 문서 하나로 만듭니다. FCDO 문서와 함께 LLM에 넣을 때 씁니다."""
    from langchain_core.documents import Document

    fetched_at, by_country = load("embassy")
    documents = []
    for slug in country_slugs:
        rows = by_country.get(SLUG_TO_ISO2.get(slug, ""))
        text = describe_embassy(rows) if rows else None
        if not text:
            continue
        documents.append(Document(
            page_content=text,
            metadata={
                "country": rows[0]["country_nm"],
                "country_slug": slug,
                "section": DATASETS["embassy"][1],
                "source": SOURCE_URL,
                "updated_at": fetched_at,
                "korean_embassy": True,
            },
        ))
    return documents


DESCRIBERS = {
    "entry_visa": describe_entry_visa,
    "travel_alarm": describe_travel_alarm,
    "embassy": describe_embassy,
}


def answer(topics: list[str], country_slugs: list[str], question: str = "") -> dict:
    """주제별·나라별 외교부 데이터로 답을 만듭니다. generation.ask 의 응답 조각과 같은 모양입니다."""
    from services.travel.parse import load_countries

    titles = load_countries()
    paragraphs = []
    sources = []
    notes = []
    dates = set()

    for topic in topics:
        fetched_at, by_country = load(topic)
        missing = []

        for slug in country_slugs:
            rows = by_country.get(SLUG_TO_ISO2.get(slug, ""))
            text = DESCRIBERS[topic](rows, question) if rows else None

            if text is None:
                missing.append(titles.get(slug, slug).removesuffix(" travel advice"))
                continue

            dates.add(fetched_at)
            paragraphs.append(text)
            sources.append({
                "number": len(sources) + 1,
                "country": rows[0]["country_nm"],
                "section": DATASETS[topic][1],
                "url": SOURCE_URL,
                "updated_at": fetched_at,
                "content": text,
            })

        if missing:
            notes.append(NO_DATA.format(label=TOPIC_LABELS[topic], names=", ".join(missing)))

    if not paragraphs:
        return {
            "answer": "\n".join(notes),
            "answerable": False,
            "citations": [],
            "sources": [],
        }

    closing = f"{CHECK_AGAIN} (외교부 데이터 받은 날짜: {', '.join(sorted(dates))})"
    return {
        "answer": "\n\n".join(paragraphs + notes + [closing]),
        "answerable": True,
        "citations": [source["number"] for source in sources],
        "sources": sources,
    }
