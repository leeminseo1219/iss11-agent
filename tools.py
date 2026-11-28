# tools.py — 에이전트 도구 3종 (search / calculate / convert)
# 전부 로컬 구현. 네트워크 호출 없음. 결정론적(같은 입력 → 같은 출력).
#
# 계약 (contract.py와 동일):
#   search(query: str, k: int = 3) -> list[dict]   # {"text", "doc_id", "score"}
#   calculate(expression: str) -> str
#   convert(value: float, src: str, dst: str) -> str
#
# 오류 처리 규칙: calculate / convert는 예외를 던지지 않고 "ERROR: ..." 문자열을 반환한다.
#   → 에이전트 루프가 도구 오류로 죽지 않고, 관측값으로 받아 다음 행동을 정할 수 있다.
# search는 결과가 없으면 빈 리스트를 반환한다 (기권 게이트의 "검색 결과 공백" 신호).

from __future__ import annotations

import ast
import json
import math
import operator
import os
import re
from pathlib import Path

# ════════════════════════════════════════════════════════════════
# 1. search — BM25 (문자 bigram 토큰화, 외부 라이브러리 없음)
# ════════════════════════════════════════════════════════════════
# 코퍼스 형식: <corpus_dir>/chunks.jsonl, 한 줄에 {"doc_id": "...", "text": "..."}
#   → prepare_corpus.py가 이 형식으로 출력한다.
# 코퍼스 위치 지정 (우선순위):
#   1) init_search("/content/corpus") 직접 호출
#   2) 환경변수 ISS11_CORPUS
#   3) 둘 다 없으면 내장 샘플 문서 (개발·단위 테스트용)

DEFAULT_K = 3

_SAMPLE_DOCS = [
    {"doc_id": "sample_001", "text": "대한민국의 수도는 서울이다. 서울은 한강을 중심으로 남북으로 나뉜다."},
    {"doc_id": "sample_002", "text": "부산은 대한민국 제2의 도시이며 최대의 항구 도시이다."},
    {"doc_id": "sample_003", "text": "광복절은 1945년 8월 15일 일제로부터 해방된 날을 기념하는 국경일이다."},
    {"doc_id": "sample_004", "text": "한글은 1443년 세종대왕이 창제하였고 1446년 훈민정음으로 반포되었다."},
    {"doc_id": "sample_005", "text": "에베레스트산의 높이는 약 8,849미터로 세계에서 가장 높은 산이다."},
    {"doc_id": "sample_006", "text": "물은 1기압에서 섭씨 100도에 끓고 섭씨 0도에 언다."},
    {"doc_id": "sample_007", "text": "상명대학교 소프트웨어학과는 서울 종로구 홍지동 캠퍼스에 있다."},
    {"doc_id": "sample_008", "text": "태양계에서 가장 큰 행성은 목성이며, 지구 지름의 약 11배이다."},
]

_index = None  # {"bm25": _BM25, "docs": list[dict], "source": str}


class _BM25:
    """BM25 (Lucene식 IDF: log(1 + (N - n + 0.5) / (n + 0.5)) → 항상 양수).
    외부 라이브러리 없이 구현해 문서 수가 적어도 점수가 0으로 뭉개지지 않는다.
    질의 토큰이 하나도 없는 문서는 정확히 0점 → search에서 제외된다."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = []
        df: dict[str, int] = {}
        for toks in corpus_tokens:
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.tfs.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        self.lens = [len(t) for t in corpus_tokens]
        n_docs = len(corpus_tokens)
        self.avgdl = (sum(self.lens) / n_docs) if n_docs else 0.0
        self.idf = {t: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        q = list(dict.fromkeys(query_tokens))  # 중복 토큰 1회만 (순서 유지)
        scores = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            scores.append(s)
        return scores


def _tokenize(text: str) -> list[str]:
    """한국어에 형태소 분석기 없이 쓸 수 있는 문자 bigram 토큰화.
    공백·문장부호를 제거하고 소문자화한 뒤 단어별 bigram을 만든다.
    1글자 단어는 그대로 토큰으로 둔다."""
    words = re.findall(r"[0-9a-zA-Z가-힣]+", text.lower())
    toks: list[str] = []
    for w in words:
        if len(w) == 1:
            toks.append(w)
        else:
            toks.extend(w[i:i + 2] for i in range(len(w) - 1))
    return toks


def _load_docs(corpus_dir: str | None) -> tuple[list[dict], str]:
    if corpus_dir is None:
        return list(_SAMPLE_DOCS), "builtin-sample"
    path = Path(corpus_dir) / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"코퍼스 파일 없음: {path} (prepare_corpus.py를 먼저 실행)")
    docs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                docs.append({"doc_id": str(d["doc_id"]), "text": d["text"]})
    if not docs:
        raise ValueError(f"코퍼스가 비어 있음: {path}")
    return docs, str(path)


def init_search(corpus_dir: str | None = None) -> str:
    """검색 인덱스를 (재)생성한다. 반환값은 인덱스 출처(로그용)."""
    global _index
    if corpus_dir is None:
        corpus_dir = os.environ.get("ISS11_CORPUS") or None
    docs, source = _load_docs(corpus_dir)
    bm25 = _BM25([_tokenize(d["text"]) for d in docs])
    _index = {"bm25": bm25, "docs": docs, "source": source}
    return source


def search_source() -> str | None:
    """현재 인덱스 출처. 결과 env 로그에 기록용."""
    return _index["source"] if _index else None


def search(query: str, k: int = DEFAULT_K) -> list[dict]:
    """BM25 상위 k개 청크. 점수 0 이하(관련 토큰 없음)는 제외 → 빈 리스트 가능."""
    if _index is None:
        init_search()
    q = _tokenize(query or "")
    if not q or k <= 0:
        return []
    scores = _index["bm25"].get_scores(q)
    # 점수 내림차순, 동점이면 코퍼스 순서(결정론 보장)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    out = []
    for i in order[:k]:
        s = float(scores[i])
        if s <= 0:
            break
        d = _index["docs"][i]
        out.append({"text": d["text"], "doc_id": d["doc_id"], "score": round(s, 4)})
    return out


# ════════════════════════════════════════════════════════════════
# 2. calculate — AST 기반 안전 계산기 (eval 사용 안 함)
# ════════════════════════════════════════════════════════════════
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "log2": math.log2,
    "exp": math.exp, "abs": abs, "round": round, "min": min, "max": max,
    "floor": math.floor, "ceil": math.ceil,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_MAX_POW = 1000          # 지수 상한 (거대 연산 방지)
_MAX_ABS = 1e100         # 결과 크기 상한


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW:
            raise ValueError("지수가 너무 큼")
        val = _BIN_OPS[type(node.op)](left, right)
        if isinstance(val, (int, float)) and abs(val) > _MAX_ABS:
            raise ValueError("결과가 너무 큼")
        return val
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError(f"허용되지 않는 식 요소: {type(node).__name__}")


def _fmt_num(x) -> str:
    """정수면 정수로, 실수면 유효숫자 10자리로. 지수 표기 없이 출력."""
    if isinstance(x, bool):
        raise ValueError("숫자가 아님")
    if isinstance(x, int):
        return str(x)
    if math.isnan(x) or math.isinf(x):
        raise ValueError("정의되지 않은 값")
    if float(x).is_integer() and abs(x) < 1e15:
        return str(int(x))
    s = f"{x:.10g}"
    if "e" in s:  # 아주 크거나 작은 수 → 고정소수점으로
        s = f"{x:.10f}".rstrip("0").rstrip(".")
    return s


def _normalize_expr(expr: str) -> str:
    expr = expr.strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)  # 1,234,567 → 1234567
    # 퍼센트: "15%" → "(15/100)". 뒤에 숫자·괄호가 오면 나머지 연산(%)으로 둔다.
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])", r"(\1/100)", expr)
    return expr


def calculate(expression: str) -> str:
    """수식을 계산해 문자열로 반환. 예: calculate("(3+4)*2") -> "14"
    지원: + - * / // % ** ^ × ÷, 괄호, 천 단위 콤마, 함수(sqrt, log, round, ...), pi, e"""
    try:
        expr = _normalize_expr(str(expression))
        if not expr:
            return "ERROR: 빈 수식"
        tree = ast.parse(expr, mode="eval")
        return _fmt_num(_eval_node(tree))
    except ZeroDivisionError:
        return "ERROR: 0으로 나눔"
    except SyntaxError:
        return f"ERROR: 수식 문법 오류: {expression}"
    except Exception as ex:  # noqa: BLE001 — 도구는 예외 대신 문자열을 반환
        return f"ERROR: {ex}"


# ════════════════════════════════════════════════════════════════
# 3. convert — 단위·통화 변환 (전부 로컬 상수표)
# ════════════════════════════════════════════════════════════════
# 각 범주: 표준단위 → 1 단위가 기준단위로 몇인지 (factor)
_UNITS: dict[str, dict[str, float]] = {
    "length": {   # 기준 m
        "m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001,
        "mile": 1609.344, "yard": 0.9144, "ft": 0.3048, "inch": 0.0254, "nmi": 1852.0,
    },
    "mass": {     # 기준 kg
        "kg": 1.0, "g": 0.001, "mg": 1e-6, "t": 1000.0,
        "lb": 0.45359237, "oz": 0.028349523125, "geun": 0.6,
    },
    "volume": {   # 기준 L
        "l": 1.0, "ml": 0.001, "m3": 1000.0, "gal": 3.785411784,
    },
    "area": {     # 기준 m2
        "m2": 1.0, "km2": 1e6, "ha": 1e4, "pyeong": 400 / 121, "acre": 4046.8564224, "ft2": 0.09290304,
    },
    "time": {     # 기준 s
        "s": 1.0, "min": 60.0, "h": 3600.0, "day": 86400.0, "week": 604800.0,
    },
    "speed": {    # 기준 m/s
        "m/s": 1.0, "km/h": 1000 / 3600, "mph": 1609.344 / 3600, "knot": 1852 / 3600,
    },
    # ⚠️ 통화: 네트워크 금지이므로 고정 환율표. 값은 임시 placeholder.
    #    평가 세트(검증 담당)의 환율 문항 정답은 반드시 이 표 기준으로 산출해야 한다.
    #    값을 바꾸면 평가 세트 동결 전에 팀 합의 후 바꿀 것.
    "currency": { # 기준 KRW (1 단위 = 몇 원)
        "KRW": 1.0, "USD": 1400.0, "EUR": 1500.0, "JPY": 9.0, "CNY": 190.0,
    },
}
_TEMPS = {"C", "F", "K"}

_ALIASES = {
    # length
    "m": "m", "meter": "m", "meters": "m", "미터": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "킬로미터": "km", "킬로": "km",
    "cm": "cm", "centimeter": "cm", "센티미터": "cm", "센티": "cm",
    "mm": "mm", "millimeter": "mm", "밀리미터": "mm",
    "mile": "mile", "miles": "mile", "mi": "mile", "마일": "mile",
    "yard": "yard", "yards": "yard", "yd": "yard", "야드": "yard",
    "ft": "ft", "foot": "ft", "feet": "ft", "피트": "ft",
    "inch": "inch", "inches": "inch", "in": "inch", "인치": "inch",
    "nmi": "nmi", "해리": "nmi",
    # mass
    "kg": "kg", "kilogram": "kg", "kilograms": "kg", "킬로그램": "kg",
    "g": "g", "gram": "g", "grams": "g", "그램": "g",
    "mg": "mg", "milligram": "mg", "밀리그램": "mg",
    "t": "t", "ton": "t", "tonne": "t", "톤": "t",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb", "파운드": "lb",
    "oz": "oz", "ounce": "oz", "ounces": "oz", "온스": "oz",
    "geun": "geun", "근": "geun",
    # volume
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "리터": "l",
    "ml": "ml", "milliliter": "ml", "밀리리터": "ml",
    "m3": "m3", "m^3": "m3", "세제곱미터": "m3",
    "gal": "gal", "gallon": "gal", "gallons": "gal", "갤런": "gal",
    # area
    "m2": "m2", "m^2": "m2", "㎡": "m2", "제곱미터": "m2",
    "km2": "km2", "km^2": "km2", "제곱킬로미터": "km2",
    "ha": "ha", "hectare": "ha", "헥타르": "ha",
    "pyeong": "pyeong", "평": "pyeong",
    "acre": "acre", "acres": "acre", "에이커": "acre",
    "ft2": "ft2", "ft^2": "ft2", "sqft": "ft2", "제곱피트": "ft2",
    # time
    "s": "s", "sec": "s", "second": "s", "seconds": "s", "초": "s",
    "min": "min", "minute": "min", "minutes": "min", "분": "min",
    "h": "h", "hr": "h", "hour": "h", "hours": "h", "시간": "h",
    "day": "day", "days": "day", "일": "day",
    "week": "week", "weeks": "week", "주": "week",
    # speed
    "m/s": "m/s", "mps": "m/s",
    "km/h": "km/h", "kph": "km/h", "kmh": "km/h", "시속": "km/h",
    "mph": "mph", "knot": "knot", "knots": "knot", "kn": "knot", "노트": "knot",
    # temperature
    "c": "C", "°c": "C", "celsius": "C", "섭씨": "C",
    "f": "F", "°f": "F", "fahrenheit": "F", "화씨": "F",
    "k": "K", "kelvin": "K", "켈빈": "K",
    # currency
    "krw": "KRW", "원": "KRW", "won": "KRW",
    "usd": "USD", "$": "USD", "달러": "USD", "dollar": "USD", "dollars": "USD",
    "eur": "EUR", "€": "EUR", "유로": "EUR", "euro": "EUR",
    "jpy": "JPY", "¥": "JPY", "엔": "JPY", "yen": "JPY",
    "cny": "CNY", "위안": "CNY", "yuan": "CNY",
}

_CATEGORY_OF = {u: cat for cat, table in _UNITS.items() for u in table}
_CATEGORY_OF.update({t: "temperature" for t in _TEMPS})


def _canon(unit: str) -> str | None:
    key = str(unit).strip().lower().replace(" ", "")
    return _ALIASES.get(key)


def _to_celsius(v: float, u: str) -> float:
    return v if u == "C" else (v - 32) * 5 / 9 if u == "F" else v - 273.15


def _from_celsius(c: float, u: str) -> float:
    return c if u == "C" else c * 9 / 5 + 32 if u == "F" else c + 273.15


def convert(value: float, src: str, dst: str) -> str:
    """단위·통화 변환. 예: convert(1, "mile", "km") -> "1.609344 km"
    반환 형식: "<값> <표준단위>" (값은 유효숫자 10자리)"""
    try:
        v = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return f"ERROR: 숫자가 아님: {value}"
    s, d = _canon(src), _canon(dst)
    if s is None:
        return f"ERROR: 알 수 없는 단위: {src}"
    if d is None:
        return f"ERROR: 알 수 없는 단위: {dst}"
    cs, cd = _CATEGORY_OF[s], _CATEGORY_OF[d]
    if cs != cd:
        return f"ERROR: 범주가 다른 단위끼리 변환 불가: {src}({cs}) → {dst}({cd})"
    try:
        if cs == "temperature":
            out = _from_celsius(_to_celsius(v, s), d)
        else:
            out = v * _UNITS[cs][s] / _UNITS[cs][d]
        return f"{_fmt_num(out)} {d}"
    except Exception as ex:  # noqa: BLE001
        return f"ERROR: {ex}"


# 에이전트(설계)에서 이름으로 도구를 찾을 때 사용
TOOLS = {"search": search, "calculate": calculate, "convert": convert}
