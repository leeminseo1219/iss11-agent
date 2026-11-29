# baselines.py — 비교 기준 P0·P1 (실험 담당)
#
#   P0: 도구 없이 질문만 넣는 단일 호출
#   P1: 같은 도구(search/calculate/convert)를 쓰는 표준 ReAct 루프 (max_iter = 6)
#       라우터·조기 종료·기권 게이트·관측값 절삭기 없음 → M과 비교하는 기준선
#
# run_eval.py가 --config P0 / P1일 때 p0(question, flags) / p1(question, flags)를 부른다.
# flags는 무시한다 (베이스라인에는 부품이 없음).
#
# 공정 비교 원칙: M과 같은 모델 팩토리(get_llm)·같은 도구·같은 프롬프트 형식(chat template)을 쓴다.

from __future__ import annotations

import os
import re

from contract import AgentResult, Flags, get_llm
from prompting import chat_prompt
import tools

# 설계 담당이 chat template을 쓰지 않기로 하면 False로 바꿔 형식을 맞춘다 (M과 반드시 동일하게)
USE_CHAT_TEMPLATE = True

MAX_ITER = 6                 # 계획서 고정값
P0_MAX_NEW_TOKENS = 64
STEP_MAX_NEW_TOKENS = 192
UNANSWERABLE = "답할 수 없음"

ANSWER_RULE = (f"답은 단어나 숫자로 짧게 한다. 숫자는 단위 없이 쓴다. "
               f"근거가 없거나 알 수 없는 질문이면 정확히 '{UNANSWERABLE}'이라고 답한다.")

P0_SYSTEM = "질문에 답하라. " + ANSWER_RULE

P1_SYSTEM = f"""너는 도구를 사용해 질문에 답하는 에이전트다. {ANSWER_RULE}

사용할 수 있는 도구:
- search: 로컬 문서에서 관련 내용을 찾는다. 입력은 검색어.
- calculate: 수식을 계산한다. 입력은 수식 (예: (3+4)*2, 200*15%).
- convert: 단위·통화를 변환한다. 입력은 '값, 원래단위, 바꿀단위' (예: 1, mile, km).

반드시 아래 형식을 따른다. 한 번에 한 단계만 쓰고, 도구 결과는 시스템이 알려준다.
- Thought: 다음에 할 일
- Action: search, calculate, convert 중 하나
- Action Input: 도구 입력
(시스템이 결과를 'Observation:'으로 알려주면 반복한다)
- 답을 알게 되면: Thought: 답을 안다 / Final Answer: 최종 답"""


def _llm():
    return get_llm(os.environ.get("ISS11_LLM", "mock"))


def _invoke(prompt: str, max_new_tokens: int, stop: list[str] | None = None) -> str:
    out = _llm().invoke(prompt, pipeline_kwargs={"max_new_tokens": max_new_tokens})
    out = out if isinstance(out, str) else getattr(out, "content", str(out))
    if stop:  # HuggingFacePipeline은 stop을 적용하지 않으므로 직접 자른다
        for s in stop:
            if s in out:
                out = out.split(s, 1)[0]
    return out


def _wrap(system: str, user: str, assistant_prefix: str = "") -> str:
    if USE_CHAT_TEMPLATE:
        return chat_prompt([{"role": "system", "content": system},
                            {"role": "user", "content": user}]) + assistant_prefix
    return f"{system}\n\n{user}\n\n{assistant_prefix}"


def _clean_answer(text: str) -> str:
    a = text.strip().splitlines()[0].strip() if text.strip() else ""
    return a.strip(" .\"'「」『』")


def _is_abstain(answer: str) -> bool:
    return UNANSWERABLE.replace(" ", "") in answer.replace(" ", "")


# ── P0 ──────────────────────────────────────────────────
def p0(question: str, flags: Flags | None = None) -> AgentResult:
    raw = _invoke(_wrap(P0_SYSTEM, question), P0_MAX_NEW_TOKENS)
    ans = _clean_answer(raw)
    return AgentResult(answer=ans, abstained=_is_abstain(ans), route=None, llm_calls=1,
                       steps=[{"type": "answer", "raw": raw}])


# ── P1 ──────────────────────────────────────────────────
_ACTION_RE = re.compile(r"Action\s*:\s*(\w+)\s*\n\s*Action Input\s*:\s*(.+)", re.S)
_FINAL_RE = re.compile(r"Final Answer\s*:\s*(.+)", re.S)


def run_tool(name: str, arg: str) -> str:
    arg = arg.strip().strip("\"'`")
    name = name.strip().lower()
    if name == "search":
        hits = tools.search(arg)
        if not hits:
            return "검색 결과 없음"
        return "\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
    if name == "calculate":
        return tools.calculate(arg)
    if name == "convert":
        parts = [p.strip() for p in re.split(r"[,\s]+", arg) if p.strip()]
        if len(parts) != 3:
            return "ERROR: convert 입력은 '값, 원래단위, 바꿀단위' 형식이어야 함"
        return tools.convert(parts[0], parts[1], parts[2])
    return f"ERROR: 알 수 없는 도구: {name}"


def p1(question: str, flags: Flags | None = None) -> AgentResult:
    scratch = ""
    steps: list[dict] = []
    calls = 0
    for it in range(MAX_ITER):
        prompt = _wrap(P1_SYSTEM, f"Question: {question}", scratch)
        out = _invoke(prompt, STEP_MAX_NEW_TOKENS, stop=["\nObservation", "Observation:"])
        calls += 1

        final = _FINAL_RE.search(out)
        act = _ACTION_RE.search(out)
        if final and (not act or final.start() < act.start()):
            ans = _clean_answer(final.group(1))
            steps.append({"iter": it, "type": "final", "raw": out})
            return AgentResult(answer=ans, abstained=_is_abstain(ans), llm_calls=calls, steps=steps)
        if not act:
            # 형식을 어김 → 형식을 상기시키고 다음 반복 (표준 ReAct의 파싱 실패 처리)
            steps.append({"iter": it, "type": "parse_error", "raw": out})
            scratch += out.rstrip() + "\nObservation: 형식 오류. Action/Action Input 또는 Final Answer로 답하라.\n"
            continue

        tool, arg = act.group(1), act.group(2).strip().splitlines()[0]
        obs = run_tool(tool, arg)
        steps.append({"iter": it, "type": "action", "tool": tool, "input": arg, "obs_chars": len(obs)})
        scratch += out[:act.start(2)] + arg + f"\nObservation: {obs}\n"

    # 상한 도달 → 답 없음
    return AgentResult(answer="", abstained=False, llm_calls=calls,
                       steps=steps + [{"type": "max_iter"}])
