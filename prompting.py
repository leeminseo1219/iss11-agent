# prompting.py — Qwen2.5 chat template 헬퍼 (P0·P1·M 공통 사용)
#
# HuggingFacePipeline에 문자열을 그대로 넣으면 Qwen의 chat template이 적용되지 않는다.
# 모든 구성이 같은 형식으로 프롬프트를 만들도록 이 함수 하나만 경유한다.
#   → 구성 간 차이가 "프롬프트 형식"이 아니라 "부품 유무"에서만 나오게 통제
#
# 사용:
#   from prompting import chat_prompt
#   llm.invoke(chat_prompt("질문 텍스트", system="한 단어로 답하라."))
#   llm.invoke(chat_prompt([{"role": "system", "content": "..."},
#                           {"role": "user", "content": "..."}]))
#
# 토크나이저를 로드하지 않고 문자열만 만든다 → mock 모드(로컬 PC)에서도 동작.
# Colab에서 tok.apply_chat_template 결과와 동일한지 검증 완료 후 사용.

from __future__ import annotations

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
# Qwen2.5 공식 template이 system 메시지가 없을 때 넣는 기본값
DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


def chat_prompt(prompt, system: str | None = None) -> str:
    """str 또는 [{"role", "content"}] 리스트 → Qwen2.5 ChatML 프롬프트 문자열.
    이미 template이 적용된 문자열이면 그대로 반환 (이중 적용 방지)."""
    if isinstance(prompt, str):
        if prompt.lstrip().startswith(IM_START):
            return prompt
        messages = [{"role": "user", "content": prompt}]
    else:
        messages = [{"role": m["role"], "content": m["content"]} for m in prompt]

    if system is not None:
        messages = [m for m in messages if m["role"] != "system"]
        messages.insert(0, {"role": "system", "content": system})
    elif not messages or messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})

    body = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in messages)
    return body + f"{IM_START}assistant\n"
