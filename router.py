from prompting import chat_prompt

def classify_question(question: str, tokenizer, model):

    # 라우터에게 질문의 처리 경로를 선택하도록 요청
    messages = [
        {
            "role": "system",
            "content": """
너는 사용자의 질문을 분석하고 적절한 처리 경로를 결정하는
질문 난이도 분류 라우터야.

질문을 읽고 아래 네 가지 유형 중 하나만 선택해.

1. DIRECT
- 외부 도구를 사용하지 않고 모델의 기존 지식만으로
  답변할 수 있는 질문

2. SINGLE_TOOL
- 도구 하나를 사용하면 해결할 수 있는 질문
- search: 로컬 문서 검색
- calculate: 수학 계산
- convert: 단위 및 통화 변환

3. FULL_REACT
- 여러 단계의 추론이 필요한 질문
- 여러 도구를 사용하거나 여러 문서의 정보를
  비교하고 분석해야 하는 질문

4. UNANSWERABLE
- 현재 제공된 정보와 사용 가능한 도구만으로
  답변할 수 없는 질문
- 사용자의 생각이나 알 수 없는 개인 정보를
  추측해야 하는 질문

[분류 예시]

질문: 대한민국의 수도는 어디야?
분류: DIRECT

질문: 100달러를 원화로 환산해 줘.
분류: SINGLE_TOOL

질문: 여러 문서를 비교해서 가장 적합한 상품을 찾아줘.
분류: FULL_REACT

질문: 내가 지금 생각하고 있는 숫자는 무엇일까?
분류: UNANSWERABLE

[주의사항]
- 도구 이름과 분류 라벨을 혼동하지 마.
- convert, search, calculate는 도구 이름이야.
- 도구 하나가 필요한 경우 반드시 SINGLE_TOOL을 선택해.
- 답변할 수 없는 질문을 임의로 추측하지 마.
- 반드시 아래 네 가지 라벨 중 하나만 출력해.

DIRECT
SINGLE_TOOL
FULL_REACT
UNANSWERABLE
"""

        },
        {
            "role": "user",
            "content": question
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=5,
        do_sample=False
    )

    input_length = inputs["input_ids"].shape[-1]

    raw_output = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    ).strip().upper()

    # 결과 파싱
    valid_routes = [
        "DIRECT",
        "SINGLE_TOOL",
        "FULL_REACT",
        "UNANSWERABLE"
    ]

    route = next(
        (r for r in valid_routes if r in raw_output),
        "FULL_REACT"
    )

    return {
        "route": route,
        "raw_output": raw_output,
        "llm_calls": 1,
        "in_tokens": input_length,
        "out_tokens": outputs.shape[-1] - input_length
    }

