# llm_counter.py — LLM 호출 수·입출력 토큰·최대 컨텍스트 계수기 (실험 담당)
#
# contract.get_transformers()가 lru_cache로 모델을 단 하나만 만든다는 점을 이용해,
# 그 모델의 generate()에 계수기를 붙인다.
# → HuggingFacePipeline / transformers pipeline / model.generate 직접 호출 등
#   어떤 경로로 부르든 모든 생성이 빠짐없이 집계된다.
# → contract.py와 설계 코드(router.py 등)는 한 줄도 수정할 필요가 없다.
#
# 사용 (run_eval.py에서):
#   from contract import get_transformers, get_llm
#   from llm_counter import attach_counter
#   tok, model = get_transformers()
#   counter = attach_counter(model, tok)    # 1회만 호출 (중복 호출해도 안전)
#   llm = get_llm("transformers")
#   counter.reset()
#   result = agent(question, flags)          # 내부에서 몇 번을 호출하든
#   counter.stats()  # {"llm_calls", "in_tokens", "out_tokens", "max_ctx_tokens"}

from __future__ import annotations

import functools


class TokenCounter:
    def __init__(self, stop_ids: set[int] | None = None):
        self.stop_ids = stop_ids or set()
        self.reset()

    def reset(self) -> None:
        self.calls = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.max_ctx = 0

    def stats(self) -> dict:
        return {"llm_calls": self.calls, "in_tokens": self.in_tokens,
                "out_tokens": self.out_tokens, "max_ctx_tokens": self.max_ctx}

    # generate()의 입력과 출력으로 문항별 값을 누적한다
    def record(self, input_ids, attention_mask, output) -> None:
        sequences = output.sequences if hasattr(output, "sequences") else output
        prompt_len = input_ids.shape[-1]
        for row in range(input_ids.shape[0]):
            # 입력: 패딩 제외 실제 토큰 수
            if attention_mask is not None:
                n_in = int(attention_mask[row].sum().item())
            else:
                n_in = prompt_len
            # 출력: 첫 종료 토큰(EOS/pad)까지 포함해서 센다. 그 뒤는 배치 패딩.
            gen = sequences[row, prompt_len:].tolist()
            n_out = len(gen)
            for i, t in enumerate(gen):
                if t in self.stop_ids:
                    n_out = i + 1
                    break
            self.calls += 1
            self.in_tokens += n_in
            self.out_tokens += n_out
            self.max_ctx = max(self.max_ctx, n_in + n_out)


def attach_counter(model, tokenizer=None) -> TokenCounter:
    """model.generate를 감싸 계수기를 붙인다. 이미 붙어 있으면 기존 계수기를 반환."""
    existing = getattr(model, "_iss11_counter", None)
    if existing is not None:
        return existing

    stop_ids: set[int] = set()
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(eos, int):
        stop_ids.add(eos)
    elif isinstance(eos, (list, tuple)):
        stop_ids.update(eos)
    if tokenizer is not None:
        for t in (tokenizer.eos_token_id, tokenizer.pad_token_id):
            if t is not None:
                stop_ids.add(t)
    counter = TokenCounter(stop_ids=stop_ids)
    original_generate = model.generate

    @functools.wraps(original_generate)
    def counted_generate(*args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        attention_mask = kwargs.get("attention_mask")
        output = original_generate(*args, **kwargs)
        if input_ids is not None:
            counter.record(input_ids, attention_mask, output)
        return output

    model.generate = counted_generate          # 인스턴스 속성으로 교체 (클래스는 그대로)
    model._iss11_counter = counter
    return counter
