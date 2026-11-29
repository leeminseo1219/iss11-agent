# score.py — 자동 채점 (단답 정규화 매칭 + 기권 판정)
#
# ⚠️ 채점 규칙은 본 실험 결과를 보기 전에 확정하고 바꾸지 않는다.
#
# 규칙
#  1. 정답이 "답할 수 없음"인 문항: abstained=True 이거나 답에 "답할 수 없음"이 들어 있으면 정답
#  2. 정답이 있는 문항에서 기권하면 오답
#  3. 숫자 정답: 답에서 뽑은 숫자 중 하나가 정답과 같으면 정답.
#     계산형(qtype="calc")만 상대오차 1%까지 허용 (반올림 차이 흡수).
#     그 외 유형(연도·개수 등)은 정확히 같아야 함 — 1945 vs 1950은 오답
#  4. 그 외: 정규화(소문자, 공백·문장부호 제거, 숫자 콤마 제거) 후
#     완전 일치 또는 정답 문자열이 답 안에 포함되면 정답 (정답 2글자 이상일 때만 포함 판정)
#  5. gold가 리스트면 그중 하나라도 맞으면 정답 (동의어·표기 변형 허용)

from __future__ import annotations

import re
import unicodedata

UNANSWERABLE = "답할 수 없음"
REL_TOL = 0.01

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = re.sub(r"(?<=\d),(?=\d)", "", t)         # 1,234 → 1234
    t = re.sub(r"[^\w가-힣.]", "", t)             # 공백·문장부호 제거 (소수점은 유지)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", "", t)      # 숫자 사이가 아닌 마침표 제거
    return t


def _numbers(text: str) -> list[float]:
    t = re.sub(r"(?<=\d),(?=\d)", "", str(text))
    return [float(x) for x in _NUM_RE.findall(t)]


def _is_number(text: str) -> bool:
    t = re.sub(r"(?<=\d),(?=\d)", "", str(text).strip())
    return re.fullmatch(r"-?\d+(?:\.\d+)?", t) is not None


def _match_one(pred: str, gold: str, tol: float) -> bool:
    if _is_number(gold):
        g = float(re.sub(r",", "", gold.strip()))
        for p in _numbers(pred):
            if p == g:
                return True
            if tol > 0 and g != 0 and abs(p - g) / abs(g) <= tol:
                return True
        return False
    np_, ng = normalize(pred), normalize(gold)
    if not ng:
        return False
    return np_ == ng or (len(ng) >= 2 and ng in np_)


def is_unanswerable(gold) -> bool:
    golds = gold if isinstance(gold, list) else [gold]
    return any(normalize(g) == normalize(UNANSWERABLE) for g in golds)


def judge(pred: str, gold, abstained: bool, qtype: str | None = None) -> bool:
    golds = gold if isinstance(gold, list) else [gold]
    if is_unanswerable(golds):
        return bool(abstained) or normalize(UNANSWERABLE) in normalize(pred)
    if abstained:
        return False
    tol = REL_TOL if qtype == "calc" else 0.0
    return any(_match_one(pred, g, tol) for g in golds)
