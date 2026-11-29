# dummy_agent.py — 설계 코드 없이 실험 하네스(러너·채점·집계)를 끝까지 검증하기 위한 가짜 에이전트.
# 플래그에 '반응'해서 구성마다 다른 값을 내야 절제 매트릭스 집계까지 검증된다.
#   router ON     → 일부 문항을 1회 호출로 끝냄 (호출 수 감소)
#   abstain_gate ON → 일부 문항에서 기권
#   truncator ON  → 최대 컨텍스트 감소
#   early_exit ON → 호출 수 상한 감소
# 결정론: (질문, 플래그) 조합마다 고정 시드 → 중단 후 재개해도 같은 결과.

import random
import time
import zlib

from contract import AgentResult, Flags

_ROUTES = ["DIRECT", "SINGLE_TOOL", "FULL_REACT", "UNANSWERABLE"]


class DummyAgent:
    def __init__(self, seed: int = 0, sleep_per_call: float = 0.01):
        self.seed = seed
        self.sleep_per_call = sleep_per_call

    def __call__(self, question: str, flags: Flags) -> AgentResult:
        key = f"{self.seed}|{question}|{sorted(flags.items())}"
        rng = random.Random(zlib.crc32(key.encode("utf-8")))

        max_calls = 4 if flags["early_exit"] else 6
        n = 1 if (flags["router"] and rng.random() < 0.4) else rng.randint(2, max_calls)
        time.sleep(self.sleep_per_call * n)  # 시간 계측 동작 확인용

        abstained = flags["abstain_gate"] and rng.random() < 0.2
        answer = "답할 수 없음" if abstained else rng.choice(["서울", "1945", "1.609344", "모름"])
        return AgentResult(
            answer=answer,
            abstained=abstained,
            route=rng.choice(_ROUTES) if flags["router"] else None,
            escalated=flags["router"] and rng.random() < 0.1,
            llm_calls=n,
            in_tokens=400 * n,
            out_tokens=60 * n,
            max_ctx_tokens=800 if flags["truncator"] else 2400,
            steps=[{"step": i, "dummy": True} for i in range(n)],
        )
