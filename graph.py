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

