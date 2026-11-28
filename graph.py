
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

from contract import get_transformers, FULL
from router import classify_question

from early_exit import should_stop

# 에이전트가 실행 중 관리할 상태
class AgentState(TypedDict):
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

    # 현재 테스트용으로 최종 답변이 생성되었다고 가정
    is_final = True

    # Early Exit 기능이 켜져 있을 때만 종료 조건 검사
    if state["flags"]["early_exit"]:
        should_end, reason = should_stop(
            is_final=is_final,
            step_count=step_count,
            max_steps=6
        )
    else:
        should_end, reason = False, "DISABLED"

    print(f"[Early Exit] 종료 여부: {should_end}, 이유: {reason}")

    return {
        "answer": "ReAct 테스트 답변입니다.",
        "step_count": step_count
    }



def gate_node(state: AgentState):
    print("[Gate] 답변 가능성 검사")

    # Gate가 꺼져 있으면 검사 생략
    if not state["flags"]["abstain_gate"]:
        print("[Gate] 비활성화 → 검사 통과")
        return {
            "abstained": False
        }

    # 현재는 테스트용으로 정보가 충분하다고 가정
    has_sufficient_info = True

    answerable, reason = check_answerability(
        has_sufficient_info=has_sufficient_info,
        is_tool_available=True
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

    # 라우터 결과에 따라 실행 경로 선택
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
    graph.add_edge("react", "gate")
    graph.add_edge("gate", END)
    graph.add_edge("abstain", END)

    return graph.compile()
