# test_harness.py — 러너·채점·더미 에이전트 테스트. 실행: python test_harness.py
# GPU·네트워크 불필요. 임시 폴더에 결과를 써서 저장소를 더럽히지 않는다.
import json
import tempfile
from pathlib import Path

from contract import ABLATIONS
from dummy_agent import DummyAgent
from score import judge, normalize
import run_eval


def check(name, cond):
    assert cond, f"[실패] {name}"
    print(f"  ✅ {name}")


print("── score.py ──")
check("정확히 일치", judge("서울", "서울", False))
check("문장 속 포함", judge("대한민국의 수도는 서울입니다.", "서울", False))
check("오답", not judge("부산", "서울", False))
check("1글자 정답은 포함 판정 안 함", not judge("이것은 2번", "이", False))
check("숫자 콤마", judge("29,032피트", "29032", False))
check("계산형 1% 이내", judge("약 1.61km", "1.609344", False, "calc"))
check("계산형 1% 초과", not judge("1.7km", "1.609344", False, "calc"))
check("계산형 아니면 근삿값 불인정", not judge("약 1.61km", "1.609344", False, "fact"))
check("연도는 정확히 (1950≠1945)", not judge("1950년", "1945", False, "fact"))
check("연도 정답", judge("1945년입니다", "1945", False, "fact"))
check("1945 vs 1 구분", not judge("1945년", "1", False))
check("정답 리스트", judge("두 번째 도시", ["제2", "2번째", "두 번째"], False))
check("답할 수 없음 + 기권", judge("", "답할 수 없음", True))
check("답할 수 없음 + 텍스트", judge("그 질문은 답할 수 없음.", "답할 수 없음", False))
check("답할 수 없음 + 답함 → 오답", not judge("홍길동", "답할 수 없음", False))
check("답 있는 문항 기권 → 오답", not judge("서울", "서울", True))
check("대소문자·공백", normalize(" Hello World ") == "helloworld")

print("── dummy_agent.py ──")
a = DummyAgent()
check("같은 입력 → 같은 출력", a("질문", ABLATIONS["M"]) == a("질문", ABLATIONS["M"]))
calls_on = sum(a(f"q{i}", ABLATIONS["M"]).llm_calls for i in range(200))
calls_off = sum(a(f"q{i}", ABLATIONS["M-router"]).llm_calls for i in range(200))
check(f"router OFF면 호출 수 증가 ({calls_on} < {calls_off})", calls_on < calls_off)
check("truncator OFF면 컨텍스트 증가",
      a("x", ABLATIONS["M-trunc"]).max_ctx_tokens > a("x", ABLATIONS["M"]).max_ctx_tokens)

print("── run_eval.py ──")
with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "M_run1.jsonl"
    base = ["--config", "M", "--run", "1", "--agent", "dummy", "--out", str(out)]

    run_eval.main(base)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    check("10문항 기록", len(rows) == 10)
    need = {"config", "run", "qid", "qtype", "pred", "gold", "correct", "abstained", "route",
            "escalated", "llm_calls", "in_tokens", "out_tokens", "latency_sec",
            "max_ctx_tokens", "peak_vram_mb", "env"}
    check("스키마 필드 전부 존재", need <= set(rows[0]))
    check("env에 해시·커밋", {"commit", "evalset_sha256", "corpus_sha256", "gpu"} <= set(rows[0]["env"]))
    check("시간 > 0", all(r["latency_sec"] > 0 for r in rows))

    # 세션이 끊긴 상황 재현: 앞 4줄 + 잘린 5번째 줄만 남김
    lines = out.read_text(encoding="utf-8").splitlines()
    out.write_text("\n".join(lines[:4]) + "\n" + lines[4][:30], encoding="utf-8")
    run_eval.main(base + ["--resume"])
    rows2 = []
    for l in out.read_text(encoding="utf-8").splitlines():
        try:
            rows2.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    qids = [r["qid"] for r in rows2]
    check("재개 후 10문항, 중복 없음", sorted(qids) == sorted(set(qids)) and len(qids) == 10)
    same = {r["qid"]: r["pred"] for r in rows} == {r["qid"]: r["pred"] for r in rows2}
    check("재개해도 결과 동일 (결정론)", same)

    run_eval.main(base + ["--resume"])
    n = sum(1 for l in out.read_text(encoding="utf-8").splitlines() if l.strip().startswith("{\"config"))
    check("다 끝난 뒤 재개 → 추가 없음", n == 10)

print("── aggregate.py ──")
import aggregate
with tempfile.TemporaryDirectory() as d:
    for cfg in ("M", "M-router"):
        for r in (1, 2):
            run_eval.main(["--config", cfg, "--run", str(r), "--agent", "dummy",
                           "--out", f"{d}/res/{cfg}_run{r}.jsonl"])
    aggregate.main(["--dir", f"{d}/res", "--out", f"{d}/rep"])
    md = Path(f"{d}/rep/summary.md").read_text(encoding="utf-8")
    check("보고 표 생성", "| M |" in md and "| M-router |" in md)
    check("회차 부족 경고", "3회 필요" in md)
    check("P1 없으면 보고 문장 생략 안내", "P1 결과가 없어" in md)
    check("CSV 생성", Path(f"{d}/rep/summary_runs.csv").exists())

print("── baselines.py ──")
import baselines
orig = baselines._invoke
try:
    baselines._invoke = lambda prompt, n, stop=None: "아무 말이나 함"
    r = baselines.p1("질문?")
    check("형식 계속 어기면 max_iter=6에서 종료", r.llm_calls == 6 and r.answer == "")
    seq = iter(["Thought: 계산\nAction: calculate\nAction Input: 2^10", "Final Answer: 1024"])
    baselines._invoke = lambda prompt, n, stop=None: next(seq)
    r = baselines.p1("2의 10제곱은?")
    check("도구 호출 후 최종 답", r.answer == "1024" and r.llm_calls == 2 and r.steps[0]["tool"] == "calculate")
    baselines._invoke = lambda prompt, n, stop=None: "Final Answer: 답할 수 없음"
    check("P1 기권 인식", baselines.p1("미래?").abstained)
    baselines._invoke = lambda prompt, n, stop=None: "답할 수 없음."
    check("P0 기권 인식", baselines.p0("미래?").abstained)
    seen = []
    baselines._invoke = lambda prompt, n, stop=None: seen.append(prompt) or "서울"
    baselines.p0("수도?")
    check("chat template 적용", seen[-1].startswith("<|im_start|>system"))
finally:
    baselines._invoke = orig
check("convert 입력 파싱", baselines.run_tool("convert", "1, mile, km") == "1.609344 km")
check("없는 도구 → ERROR 문자열", baselines.run_tool("foo", "x").startswith("ERROR"))

print("\n🎉 test_harness.py 전체 통과")
