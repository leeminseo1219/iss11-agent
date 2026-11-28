from typing import TypedDict, Literal


class AgentState(TypedDict):
    # 사용자 질문
    question: str

    # 라우터 분류 결과
    route: Literal[
        "DIRECT",
        "SINGLE_TOOL",
        "FULL_REACT",
        "UNANSWERABLE"
    ]

    # 최종 답변
    answer: str

    # 답변 불가능 여부
    abstained: bool

    # 폴백으로 FULL_REACT에 승격되었는지
    escalated: bool

    # LLM 호출 횟수
    llm_calls: int

    # 현재 추론 단계
    step_count: int

    # 도구 실행 결과
    observations: list

    # 추론 과정 기록
    steps: list

from contract import Flags
from router import classify_question
from early_exit import should_stop
from gate import check_answerability
from truncate import truncate_observation


# 1. Router 실행
def run_router(question, flags, tokenizer=None, model=None):

    # Router가 꺼져 있으면 FULL_REACT 경로로 통과
    if not flags["router"]:
        return {
            "route": "FULL_REACT",
            "raw_output": "ROUTER_DISABLED"
        }

    return classify_question(question, tokenizer, model)


# 2. Early Exit 실행
def run_early_exit(is_final, step_count, flags, max_steps=6):

    # Early Exit이 꺼져 있으면 계속 진행
    if not flags["early_exit"]:
        return False, "DISABLED"

    return should_stop(is_final, step_count, max_steps)


# 3. Gate 실행
def run_gate(has_sufficient_info, is_tool_available, flags):

    # Gate가 꺼져 있으면 기권 판단을 생략
    if not flags["abstain_gate"]:
        return True, "BYPASS"

    return check_answerability(
        has_sufficient_info,
        is_tool_available
    )


# 4. Truncate 실행
def run_truncate(observation, flags, max_chars=300):

    # Truncate가 꺼져 있으면 원본 그대로 전달
    if not flags["truncator"]:
        return observation

    return truncate_observation(observation, max_chars)

