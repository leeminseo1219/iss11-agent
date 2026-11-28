# test_tools.py — tools.py 단위 테스트. 실행: python test_tools.py
# GPU·네트워크 불필요. 실패하면 AssertionError로 어느 항목인지 표시된다.
import json
import tempfile
from pathlib import Path

import tools
from tools import calculate, convert, init_search, search, search_source


def check(name, got, expected):
    assert got == expected, f"[{name}] 기대 {expected!r}, 실제 {got!r}"
    print(f"  ✅ {name}: {got!r}")


print("── search (내장 샘플) ──")
print("  인덱스:", init_search(None))
r = search("대한민국의 수도는 어디인가?")
assert isinstance(r, list) and 0 < len(r) <= 3, r
assert set(r[0]) == {"text", "doc_id", "score"}, r[0]
check("수도 질문 1위 문서", r[0]["doc_id"], "sample_001")
assert all(r[i]["score"] >= r[i + 1]["score"] for i in range(len(r) - 1)), "점수 정렬 오류"
check("k=1", len(search("광복절은 언제인가", k=1)), 1)
check("광복절 1위", search("광복절은 언제인가", k=1)[0]["doc_id"], "sample_003")
check("무관한 질문 → 빈 결과", search("xyzqwv"), [])
check("빈 질문", search(""), [])
check("결정성", search("서울 한강") == search("서울 한강"), True)

print("── search (chunks.jsonl 코퍼스) ──")
with tempfile.TemporaryDirectory() as d:
    rows = [{"doc_id": "d001_c00", "text": "토성의 고리는 얼음과 암석으로 이루어져 있다."},
            {"doc_id": "d002_c00", "text": "화성은 붉은 행성이라고 불린다."}]
    (Path(d) / "chunks.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
    init_search(d)
    assert search_source().endswith("chunks.jsonl")
    check("코퍼스 검색", search("붉은 행성")[0]["doc_id"], "d002_c00")
init_search(None)  # 샘플로 복귀

print("── calculate ──")
check("사칙연산", calculate("(3+4)*2"), "14")
check("나눗셈 실수", calculate("10/4"), "2.5")
check("정수 결과 실수형", calculate("10/2"), "5")
check("거듭제곱 ^", calculate("2^10"), "1024")
check("천 단위 콤마", calculate("1,234,567 + 1"), "1234568")
check("곱셈 기호 ×÷", calculate("6 × 7 ÷ 2"), "21")
check("퍼센트", calculate("200 * 15%"), "30")
check("나머지 연산", calculate("10 % 3"), "1")
check("sqrt", calculate("sqrt(16)"), "4")
check("round", calculate("round(3.14159, 2)"), "3.14")
check("pi", calculate("round(pi, 4)"), "3.1416")
check("음수", calculate("-5 + 2"), "-3")
check("0으로 나눔", calculate("1/0"), "ERROR: 0으로 나눔")
assert calculate("__import__('os')").startswith("ERROR"), "보안: 함수 호출 차단 실패"
assert calculate("2**99999").startswith("ERROR"), "거대 지수 차단 실패"
assert calculate("abc").startswith("ERROR")
assert calculate("").startswith("ERROR")

print("── convert ──")
check("마일→km", convert(1, "mile", "km"), "1.609344 km")
check("한글 단위", convert(10, "킬로미터", "마일"), "6.213711922 mile")
check("파운드→kg", convert(1, "lb", "kg"), "0.45359237 kg")
check("평→m2", convert(1, "평", "m2"), "3.305785124 m2")
check("섭씨→화씨", convert(100, "C", "F"), "212 F")
check("화씨→섭씨", convert(32, "°F", "섭씨"), "0 C")
check("켈빈", convert(0, "C", "K"), "273.15 K")
check("시간", convert(2, "시간", "분"), "120 min")
check("속도", convert(100, "km/h", "m/s"), "27.77777778 m/s")
check("통화", convert(100, "USD", "KRW"), "140000 KRW")
check("콤마 문자열 값", convert("1,000", "g", "kg"), "1 kg")
assert convert(1, "km", "kg").startswith("ERROR: 범주가 다른"), "범주 검사 실패"
assert convert(1, "furlong", "km").startswith("ERROR: 알 수 없는 단위")
assert convert("abc", "km", "m").startswith("ERROR: 숫자가 아님")

print("── 계약 시그니처 ──")
check("TOOLS 키", sorted(tools.TOOLS), ["calculate", "convert", "search"])

print("\n🎉 tools.py 테스트 전체 통과")
