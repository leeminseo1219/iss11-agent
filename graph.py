from prompting import chat_prompt

import json
from tools import TOOLS

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

from contract import AgentResult, get_transformers, FULL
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



def generate_final_answer(question, observations, tokenizer, model):
    messages = [
        {
            "role": "system",
            "content": """
너는 도구 실행 결과를 바탕으로 사용자에게 답변하는 AI야.
도구 결과에 있는 정보만 사용해서 정확하고 자연스럽게 답변해.
모르는 내용은 지어내지 마.
반드시 한국어로만 간결하게 답변해.
중국어나 다른 언어를 사용하지 마.
"""
        },
        {
            "role": "user",
            "content": f"""
질문: {question}

도구 실행 결과:
{observations}

위 결과를 바탕으로 질문에 답해 줘.
"""
        }
    ]

    prompt = chat_prompt(messages)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False
    )

    input_length = inputs["input_ids"].shape[-1]

    answer = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    ).strip()

    return {
        "answer": answer,
        "llm_calls": 1,
        "in_tokens": input_length,
        "out_tokens": outputs.shape[-1] - input_length
    }

def generate_direct_answer(question, tokenizer, model):
    messages = [
        {
            "role": "system",
            "content": """
너는 일반 지식 질문에 답하는 AI야.
외부 도구나 도구 실행 결과를 요구하지 마.
모델이 알고 있는 지식을 바탕으로 질문에 답해.
반드시 한국어로만 간결하게 답변해.
중국어나 다른 언어를 사용하지 마.
모르는 내용은 추측하지 말고 '답할 수 없음'이라고 답해.
"""
        },
        {
            "role": "user",
            "content": question
        }
    ]

    prompt = chat_prompt(messages)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False
    )

    input_length = inputs["input_ids"].shape[-1]

    answer = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    ).strip()

    return {
        "answer": answer,
        "llm_calls": 1,
        "in_tokens": input_length,
        "out_tokens": outputs.shape[-1] - input_length
    }
    
def answer_node(state: AgentState):
    print("[Answer] 최종 답변 생성")

    tokenizer, model = get_transformers()

    if state["route"] == "DIRECT":
        print("[Answer] DIRECT 전용 답변 생성")

        result = generate_direct_answer(
            state["question"],
            tokenizer,
            model
        )

    else:
        result = generate_final_answer(
            state["question"],
            state.get("observations", []),
            tokenizer,
            model
        )

    return {
        "answer": result["answer"],
        "llm_calls": state["llm_calls"] + result["llm_calls"]
    }



def finalize_node(state: AgentState):
    print("[Finalize] 도구 결과 기반 최종 답변 생성")

    tokenizer, model = get_transformers()

    result = generate_final_answer(
        state["question"],
        state.get("observations", []),
        tokenizer,
        model
    )

    answer = result["answer"]

    refusal_phrases = [
        "답할 수 없음",
        "답변할 수 없음",
        "답할 수 없습니다",
        "답할 수 없어요",
        "답변할 수 없습니다",
        "정보가 부족",
        "알 수 없습니다",
        "확인할 수 없습니다",
        "찾을 수 없습니다",
        "찾지 못했습니다",
        "모르겠습니다"
    ]

    is_refusal = any(
        phrase in answer for phrase in refusal_phrases
    )

    abstained = (
        state["flags"]["abstain_gate"]
        and is_refusal
    )

    if abstained:
        print("[Finalize] 답변 보류 표현 감지")

    return {
        "answer": answer,
        "abstained": abstained,
        "llm_calls": state["llm_calls"] + result["llm_calls"]
    }


def select_tool(question, observations, tokenizer, model):

    messages = [
        {
            "role": "system",
            "content": """
너는 AI 에이전트의 도구 선택기야.

사용자의 질문을 해결하기 위해 적절한 도구 하나를 선택해.
반드시 JSON 형식으로만 출력해.

사용 가능한 도구:

1. search
- 로컬 문서 검색
- 형식: {"tool": "search", "args": {"query": "검색어", "k": 3}}

2. calculate
- 수학 계산
- 형식: {"tool": "calculate", "args": {"expression": "계산식"}}

3. convert
- 단위 및 통화 변환
- 형식: {"tool": "convert", "args": {"value": 100, "src": "USD", "dst": "KRW"}}

4. none
- 이전 도구 실행 결과만으로 질문에 답할 수 있을 때 선택

중요:
- 이전 도구 실행 결과가 비어 있다면 none을 절대 선택하지 마.
- 첫 번째 단계에서는 반드시 적절한 도구를 선택해.
- 도구 실행 결과가 충분할 때만 none을 선택해.
- 질문 해결에 필요한 도구를 선택해.
- JSON 이외의 설명은 출력하지 마.
"""
        },
        {
            "role": "user",
            "content": f"""
질문: {question}

이전 도구 실행 결과:
{observations}

적절한 도구를 JSON으로 선택해.
"""
        }
    ]

    prompt = chat_prompt(messages)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False
    )

    input_length = inputs["input_ids"].shape[-1]

    raw_output = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    ).strip()

    # 모델이 ```json 블록이나 설명을 붙여도 { ... } 부분만 잘라서 읽는다
    fallback_search = ("search", {"query": question, "k": 3})
    start, end = raw_output.find("{"), raw_output.rfind("}")
    try:
        if start == -1 or end == -1:
            raise ValueError("JSON 없음")
        result = json.loads(raw_output[start:end + 1])
        tool_name = result.get("tool", "none")
        args = result.get("args", {})
        if not isinstance(args, dict):
            raise ValueError("args 형식 오류")
    except (json.JSONDecodeError, AttributeError, ValueError):
        tool_name, args = "none", {}

    valid_tools = ["search", "calculate", "convert", "none"]
    if tool_name not in valid_tools:
        tool_name, args = "none", {}

    # 첫 단계(관찰 없음)에서는 파싱 실패·none 모두 검색으로 대체
    if not observations and tool_name == "none":
        return fallback_search

    return tool_name, args


def react_node(state: AgentState):
    print("[ReAct] 도구 및 추론 실행")

    step_count = state["step_count"] + 1
    observations = state.get("observations", [])
    steps = state.get("steps", [])

    tokenizer, model = get_transformers()
    no_more_tools = False

    try:
        tool_name, args = select_tool(
            state["question"],
            observations,
            tokenizer,
            model
        )

        print(f"[Tool Selection] 선택된 도구: {tool_name}")
        print(f"[Tool Selection] 인자: {args}")

        if tool_name == "none":
            print("[ReAct] 추가 도구 실행 불필요")
            no_more_tools = True

        elif any(
            step["tool"] == tool_name and step["args"] == args
            for step in steps
        ):
            print("[ReAct] 동일한 도구와 인자 반복 감지")
            no_more_tools = True

        else:
            print("[ReAct] 실제 도구 실행")
            result = TOOLS[tool_name](**args)
            observation = str(result).strip()

            steps.append({
                "tool": tool_name,
                "args": args,
                "result": observation
            })

            # 실제 검색 결과가 있을 때만 observations에 추가
            if observation not in ["", "[]", "{}", "None", "null"]:
                observations.append(observation)
            else:
                print("[ReAct] 도구 실행 결과가 비어 있음")

    except Exception as e:
        print(f"[ReAct 오류] {e}")
        observation = f"도구 실행 오류: {e}"
        observations.append(observation)

    if state["flags"]["truncator"]:
        observations = list(dict.fromkeys(observations))
        observations = [
            truncate_observation(obs)
            for obs in observations
        ]
        print("[Truncator] 중복 제거 및 길이 제한 적용")
    else:
        print("[Truncator] 비활성화 → 원본 유지")

    # 실제로 유효한 관찰 결과가 있는지 확인
    has_useful_info = any(
        str(obs).strip() not in ["", "[]", "{}", "None", "null"]
        for obs in observations
    )

    max_ctx_tokens = estimate_context_tokens(observations)

    if no_more_tools:
        should_end = True
        reason = "SUFFICIENT_INFO" if has_useful_info else "NO_NEW_INFO"

    elif state["flags"]["early_exit"]:
        should_end, reason = should_stop(
            is_final=False,
            step_count=step_count,
            has_useful_info=has_useful_info,
            max_steps=6
        )

    else:
        should_end = False
        reason = "DISABLED"

    print(f"[Early Exit] 종료 여부: {should_end}, 이유: {reason}")
    print(f"[Context] 추정 토큰 수: {max_ctx_tokens}")

    return {
        "answer": observations[-1] if observations else "",
        "step_count": step_count,
        "observations": observations,
        "steps": steps,
        "max_ctx_tokens": max_ctx_tokens,
        "early_exit_triggered": should_end,
        "early_exit_reason": reason,
        "llm_calls": state["llm_calls"] + 1
    }

def gate_node(state: AgentState):
    print("[Gate] 답변 가능성 검사")

    if not state["flags"]["abstain_gate"]:
        print("[Gate] 비활성화 → 검사 통과")
        return {"abstained": False}

    route = state["route"]
    answer = state.get("answer", "").strip()
    observations = state.get("observations", [])

    refusal_phrases = [
        "답할 수 없음",
        "답변할 수 없음",
        "답할 수 없습니다",
        "답할 수 없어요",
        "답변할 수 없습니다",
        "정보가 부족",
        "알 수 없습니다",
        "확인할 수 없습니다",
        "모르겠습니다"
    ]

    is_refusal = any(
        phrase in answer for phrase in refusal_phrases
    )

    # DIRECT는 답변 보류 표현이 있는지 검사
    if route == "DIRECT":
        has_sufficient_info = bool(answer) and not is_refusal

    # SINGLE_TOOL / FULL_REACT는 실제 도구 근거도 검사
    else:
        has_observation = any(
            str(obs).strip() not in ["", "[]", "{}", "None", "null"]
            for obs in observations
        )

        has_sufficient_info = (
            bool(answer)
            and has_observation
            and not is_refusal
        )

    answerable, reason = check_answerability(
        has_sufficient_info=has_sufficient_info,
        is_tool_available=False
    )

    print(f"[Gate] 답변 가능 여부: {answerable}, 이유: {reason}")

    return {
        "abstained": not answerable
    }

def fallback_node(state: AgentState):
    print("[Fallback] 답변 근거 부족 → FULL_REACT로 승격")

    return {
        "route": "FULL_REACT",
        "answer": "",
        "abstained": False,
        "escalated": True,
        "step_count": 0,
        "steps": [],
        "early_exit_triggered": False,
        "early_exit_reason": ""
    }

# 4. 답변 불가 노드
def abstain_node(state: AgentState):
    print("[Abstain] 답변 보류")
    return {
        "answer": "정보가 부족하여 답변할 수 없습니다.",
        "abstained": True
    }


# 그래프 생성

def route_after_gate(state: AgentState):
    if state["abstained"]:
        # 최초 DIRECT / SINGLE_TOOL 경로에서만 승격
        if (
            state["route"] in ["DIRECT", "SINGLE_TOOL"]
            and not state["escalated"]
        ):
            return "fallback"

        return "abstain"

    if state["route"] == "DIRECT":
        return "end"

    return "finalize"


def route_after_finalize(state: AgentState):
    if state["abstained"]:
        if (
            state["route"] == "SINGLE_TOOL"
            and not state["escalated"]
        ):
            return "fallback"

        return "abstain"

    return "end"
def route_after_react(state: AgentState):
    # SINGLE_TOOL은 도구 한 번 실행 후 종료
    if state["route"] == "SINGLE_TOOL":
        return "gate"

    # Early Exit가 작동하면 종료
    if state["early_exit_triggered"]:
        return "gate"

    # 최대 6단계 도달 시 종료
    if state["step_count"] >= 6:
        return "gate"

    # 아직 추가 추론이 필요하면 ReAct 반복
    return "react"

    
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("answer", answer_node)
    graph.add_node("react", react_node)
    graph.add_node("gate", gate_node)
    graph.add_node("fallback", fallback_node)
    graph.add_node("abstain", abstain_node)
    graph.add_node("finalize", finalize_node)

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

    graph.add_conditional_edges(
        "react",
        route_after_react,
        {
            "react": "react",
            "gate": "gate"
        }
    )

    graph.add_conditional_edges(
        "gate",
        route_after_gate,
        {
            "fallback": "fallback",
            "abstain": "abstain",
            "finalize": "finalize",
            "end": END
        }
    )

    graph.add_edge("fallback", "react")

    graph.add_conditional_edges(
        "finalize",
        route_after_finalize,
        {
            "fallback": "fallback",
            "abstain": "abstain",
            "end": END
        }
    )

    return graph.compile()

# ── 실험 러너 연결 지점 (run_eval.py가 from graph import run_agent로 호출) ──────────
_APP = None


def run_agent(question: str, flags: dict) -> AgentResult:
    """질문 하나를 그래프로 처리해 AgentResult로 돌려준다.
    시간·VRAM·호출 수·토큰은 러너가 바깥에서 측정한다 (llm_counter가 model.generate를 계수)."""
    global _APP
    if _APP is None:
        _APP = build_graph()  # 그래프는 한 번만 컴파일

    init: AgentState = {
        "question": question,
        "flags": dict(flags),
        "route": "FULL_REACT",
        "answer": "",
        "abstained": False,
        "escalated": False,
        "llm_calls": 0,
        "step_count": 0,
        "observations": [],
        "steps": [],
        "max_ctx_tokens": 0,
        "early_exit_triggered": False,
        "early_exit_reason": "",
    }
    out = _APP.invoke(init, config={"recursion_limit": 50})

    return AgentResult(
        answer=str(out.get("answer", "")),
        abstained=bool(out.get("abstained", False)),
        route=out.get("route"),
        escalated=bool(out.get("escalated", False)),
        llm_calls=int(out.get("llm_calls", 0)),
        max_ctx_tokens=int(out.get("max_ctx_tokens", 0)),
        steps=list(out.get("steps", [])),
    )
