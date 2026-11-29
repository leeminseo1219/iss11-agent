# mock_llm.py — 개발·로컬 테스트용 가짜 LLM (GPU·모델 다운로드 불필요)
#
# contract.get_llm("mock")이 불러온다. get_llm("transformers")가 돌려주는 HuggingFacePipeline과
# 사용법이 같다:  llm.invoke(prompt: str, pipeline_kwargs={...}) -> str
#   - langchain_core가 설치되어 있으면 LangChain LLM으로 동작 (| 파이프, batch, bind 등 지원)
#   - 없으면 같은 invoke 인터페이스의 일반 클래스로 동작
#
# 응답 규칙 (결정론적 — 같은 프롬프트면 항상 같은 응답)
#   1. 라우터 프롬프트 (DIRECT/SINGLE_TOOL/FULL_REACT/UNANSWERABLE이 모두 들어 있음)
#      → 질문 키워드로 라벨 하나 반환
#   2. ReAct 프롬프트 ("Action"과 "Observation"이 들어 있음)
#      → Observation이 없으면 search 행동, 있으면 Final Answer
#   3. 그 외 → 짧은 답
# 실제 모델의 품질을 흉내 내는 게 아니라, 그래프 배선·파싱·러너 연결을 검증하는 용도다.

from __future__ import annotations

import re
import zlib
from typing import Any

_LABELS = ["DIRECT", "SINGLE_TOOL", "FULL_REACT", "UNANSWERABLE"]
_IM_USER = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def _last_user_text(prompt: str) -> str:
    """chat template이 적용된 프롬프트면 마지막 user 메시지만 꺼낸다."""
    found = _IM_USER.findall(prompt)
    return found[-1] if found else prompt


def _question_of(text: str) -> str:
    m = re.search(r"(?:질문|Question)\s*[:：]\s*(.+)", text)
    return (m.group(1) if m else text).strip().splitlines()[0][:200]


def _route(question: str) -> str:
    q = question
    if re.search(r"20[5-9]\d년|21\d\d년|내일|다음 주|어젯밤|제가|우리 |그 사람|그 영화|거기", q):
        return "UNANSWERABLE"
    if re.search(r"환율|몇 원|계산|%|km|시속|넓이|이자|할인", q):
        return "SINGLE_TOOL"
    if q.count("의 ") >= 2 or "차이" in q:
        return "FULL_REACT"
    return "DIRECT" if zlib.crc32(q.encode()) % 2 == 0 else "SINGLE_TOOL"


def respond(prompt: str, max_new_tokens: int = 256, stop: list[str] | None = None) -> str:
    text = _last_user_text(prompt)
    full = prompt

    if all(lbl in full for lbl in _LABELS):
        out = _route(_question_of(text))
    elif "Action" in full and "Observation" in full:
        n_obs = len(re.findall(r"^Observation\s*:", full, re.M))
        if n_obs == 0:
            out = f"Thought: 근거를 찾아야 한다.\nAction: search\nAction Input: {_question_of(text)}"
        else:
            last = full.rsplit("Observation", 1)[-1]
            snippet = re.sub(r"\s+", " ", last.split(":", 1)[-1]).strip()[:20] or "모름"
            out = f"Thought: 근거가 충분하다.\nFinal Answer: {snippet}"
    else:
        out = "모의 응답"

    if stop:
        for s in stop:
            if s and s in out:
                out = out.split(s, 1)[0]
    # max_new_tokens 흉내: 대략 글자 수로 자른다 (라우터 5토큰 제한 등 확인용)
    return out[: max(1, max_new_tokens * 4)]


def _max_tokens(kwargs: dict) -> int:
    pk = kwargs.get("pipeline_kwargs") or {}
    return int(pk.get("max_new_tokens", kwargs.get("max_new_tokens", 256)))


try:
    from langchain_core.language_models.llms import LLM

    class MockLLM(LLM):
        """LangChain LLM 호환 가짜 모델 (HuggingFacePipeline과 같은 사용법)."""

        @property
        def _llm_type(self) -> str:
            return "iss11-mock"

        def _call(self, prompt: str, stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> str:
            return respond(prompt, _max_tokens(kwargs), stop)

except ImportError:  # langchain_core가 없는 환경

    class MockLLM:  # type: ignore[no-redef]
        """langchain_core 없이도 invoke(prompt) -> str 로 동작하는 가짜 모델."""

        def invoke(self, prompt: str, stop: list[str] | None = None, **kwargs: Any) -> str:
            return respond(str(prompt), _max_tokens(kwargs), stop)

        __call__ = invoke
