
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

from contract import get_transformers, FULL
from router import classify_question

from early_exit import should_stop

from gate import check_answerability
from truncate import truncate_observation, estimate_context_tokens

# 에이전트가 실행 중 관리할 상태
class AgentState(TypedDict):
    max_ctx_tokens: int
    question: str
    route: Literal[
        "DIRECT", "SINGLE_TOOL", "FULL_REACT", "UNANSWERABLE"
    ]
    answer: str
    abstained: bool
    escalated: bool
    llm_calls: int
    step_count: int
    observations: list
    steps: list
    flags: dict
    
    early_exit_triggered: bool
    early_exit_reason: str

def router_node(state: AgentState):
    flags = state["flags"]

    # Router 기능이 꺼져 있으면 기본 ReAct 경로로 이동
    if not flags["router"]:
        print("[Router] 비활성화 → FULL_REACT")
        return {
            "route": "FULL_REACT"
        }

    print("[Router] 실제 질문 분류")

    tokenizer, model = get_transformers()

    result = classify_question(
        state["question"],
        tokenizer,
        model
    )

    return {
        "route": result["route"],
        "llm_calls": state["llm_calls"] + result.get("llm_calls", 1)
    }

# 2. 답변 생성 노드 (현재는 테스트용)
def answer_node(state: AgentState):
    print("[Answer] 답변 생성")
    return {
        "answer": "테스트 답변입니다."
    }





def react_node(state: AgentState):
    print("[ReAct] 도구 및 추론 실행")

    step_count = state["step_count"] + 1
    observations = state.get("observations", [])

    # Truncator ON/OFF
    if state["flags"]["truncator"]:
        observations = list(dict.fromkeys(observations))
        observations = [
            truncate_observation(obs)
            for obs in observations
        ]
        print("[Truncator] 중복 제거 및 길이 제한 적용")
    else:
        print("[Truncator] 비활성화 → 원본 유지")

    max_ctx_tokens = estimate_context_tokens(observations)

    # Early Exit ON/OFF
    if state["flags"]["early_exit"]:
        should_end, reason = should_stop(
            is_final=False,
            step_count=step_count,
            has_useful_info=len(observations) > 0,
            max_steps=6
        )
    else:
        should_end = False
        reason = "DISABLED"

    print(f"[Early Exit] 종료 여부: {should_end}, 이유: {reason}")
    print(f"[Context] 추정 토큰 수: {max_ctx_tokens}")

    return {
        "answer": "ReAct 테스트 답변입니다.",
        "step_count": step_count,
        "observations": observations,
        "max_ctx_tokens": max_ctx_tokens,
        "early_exit_triggered": should_end,
        "early_exit_reason": reason
    }



def gate_node(state: AgentState):
    print("[Gate] 답변 가능성 검사")

    # Gate가 꺼져 있으면 검사 생략
    if not state["flags"]["abstain_gate"]:
        print("[Gate] 비활성화 → 검사 통과")
        return {"abstained": False}

    # 현재 질문의 처리 경로 확인
    route = state["route"]
    answer = state.get("answer", "")
    observations = state.get("observations", [])

    # 직접 답변 경로는 생성된 답변이 있으면 통과
    if route == "DIRECT":
        has_sufficient_info = bool(answer.strip())

    # 도구 사용 경로는 도구 결과가 있어야 통과
    else:
        has_sufficient_info = (
            bool(answer.strip()) and len(observations) > 0
        )

    answerable, reason = check_answerability(
        has_sufficient_info=has_sufficient_info,
        is_tool_available=False
    )

    print(f"[Gate] 답변 가능 여부: {answerable}, 이유: {reason}")

    return {
        "abstained": not answerable
    }



# 4. 답변 불가 노드
def abstain_node(state: AgentState):
    print("[Abstain] 답변 보류")
    return {
        "answer": "정보가 부족하여 답변할 수 없습니다.",
        "abstained": True
    }


# 그래프 생성

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("answer", answer_node)
    graph.add_node("react", react_node)
    graph.add_node("gate", gate_node)
    graph.add_node("abstain", abstain_node)

    graph.set_entry_point("router")

    def route_next(state: AgentState):
        if state["route"] == "DIRECT":
            return "answer"
        elif state["route"] == "UNANSWERABLE":
            return "abstain"
        else:
            return "react"

    graph.add_conditional_edges(
        "router",
        route_next,
        {
            "answer": "answer",
            "react": "react",
            "abstain": "abstain"
        }
    )

    graph.add_edge("answer", "gate")

    def route_after_react(state: AgentState):
        if state["early_exit_triggered"]:
            return "gate"
        if state["step_count"] >= 6:
            return "gate"
        return "react"

    graph.add_conditional_edges(
        "react",
        route_after_react,
        {
            "react": "react",
            "gate": "gate"
        }
    )

    def route_after_gate(state: AgentState):
        if state["abstained"]:
            return "abstain"
        return "end"

    graph.add_conditional_edges(
        "gate",
        route_after_gate,
        {
            "abstain": "abstain",
            "end": END
        }
    )

    graph.add_edge("abstain", END)

    return graph.compile()


