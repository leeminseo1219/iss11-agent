# contract.py
# 설계 담당과 실험 담당이 함께 사용하는 공통 인터페이스
# 모델 서빙: Hugging Face Transformers + 4-bit NF4 양자화
#
# 사용 전 설치:
# pip install -U transformers accelerate bitsandbytes
# pip install -U langchain-core langchain-huggingface
#
# MockLLM을 사용하려면 같은 폴더에 mock_llm.py가 있어야 합니다.

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Protocol, TypedDict

Route = Literal["DIRECT", "SINGLE_TOOL", "FULL_REACT", "UNANSWERABLE"]


class Flags(TypedDict):
    router: bool
    early_exit: bool
    abstain_gate: bool
    truncator: bool


FULL: Flags = {
    "router": True,
    "early_exit": True,
    "abstain_gate": True,
    "truncator": True,
}

# 계획서의 5개 절제 구성
ABLATIONS: dict[str, Flags] = {
    "M": FULL.copy(),
    "M-router": {**FULL, "router": False},
    "M-early": {**FULL, "early_exit": False},
    "M-gate": {**FULL, "abstain_gate": False},
    "M-trunc": {**FULL, "truncator": False},
}


@dataclass
class AgentResult:
    """설계 담당이 반환하는 결과.
    latency_sec와 peak_vram_mb는 실험 담당이 바깥에서 측정합니다.
    """
    answer: str
    abstained: bool = False
    route: Route | None = None
    escalated: bool = False
    llm_calls: int = 0
    in_tokens: int = 0
    out_tokens: int = 0
    max_ctx_tokens: int = 0
    steps: list[dict] = field(default_factory=list)


class Agent(Protocol):
    def __call__(self, question: str, flags: Flags) -> AgentResult:
        ...

@lru_cache(maxsize=1)
def get_transformers():
    """Transformers 모델과 토크나이저를 한 번만 로드한다."""

    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        BitsAndBytesConfig
    )

    model_id = "Qwen/Qwen2.5-7B-Instruct"

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map="auto"
    )

    return tokenizer, model


# 도구 계약 (실험 담당 구현, 설계 담당은 이 시그니처에 맞춰 호출)
# search(query: str, k: int = 3) -> list[dict]
# 반환 예시: {"text": "...", "doc_id": "...", "score": 0.0}
# calculate(expression: str) -> str
# convert(value: float, src: str, dst: str) -> str


@lru_cache(maxsize=2)
def get_llm(mode: str = "mock"):
    """모든 실험 구성이 공통으로 사용하는 모델 팩토리.

    mode="mock": 개발/단위 테스트용 MockLLM 반환
    mode="transformers": Qwen2.5-7B-Instruct를 Transformers 4-bit로 로드

    실제 모델은 최초 한 번만 로드하고 같은 프로세스에서는 재사용합니다.
    외부 API를 호출하지 않습니다.
    """
    if mode == "mock":
        from mock_llm import MockLLM
        return MockLLM()

    if mode != "transformers":
        raise ValueError(
            "mode는 'mock' 또는 'transformers'만 사용할 수 있습니다."
        )

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        pipeline,
    )
    from langchain_huggingface import HuggingFacePipeline

    model_id = "Qwen/Qwen2.5-7B-Instruct"

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
tokenizer, model = get_transformers()


    text_generation_pipeline = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=False,
        return_full_text=False,
    )

    return HuggingFacePipeline(pipeline=text_generation_pipeline)
