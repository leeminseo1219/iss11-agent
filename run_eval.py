# run_eval.py — 평가 러너 (실험 담당)
#
# 사용 예:
#   [로컬, 하네스 검증]  python run_eval.py --config M --run 1 --agent dummy
#   [Colab, 실제 실행]   python run_eval.py --config M-early --run 1 --agent graph --llm transformers \
#                          --evalset data/evalset.jsonl --corpus /content/corpus \
#                          --out "/content/drive/MyDrive/iss11_results/M-early_run1.jsonl" --resume
#
# 동작
#  - 문항마다 시간(perf_counter)·VRAM(폴링)·호출 수·토큰을 측정해 JSONL 한 줄씩 즉시 기록(flush+fsync)
#  - --resume: 출력 파일에 이미 있는 (config, run, qid)는 건너뛰고 이어서 append
#  - --llm transformers: T4가 아니면 실행 거부, 모델에 토큰 계수기 부착 → 계수기 값으로 기록
#  - 모델 로드 시간은 측정에서 제외 (문항 단위만)

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from contract import ABLATIONS, FULL
from metrics import VramMonitor, env_info, gpu_name
from score import judge

BASELINES = ("P0", "P1")
ALL_CONFIGS = list(ABLATIONS) + list(BASELINES)
DEFAULT_EVALSET = "data/evalset_sample.jsonl"


# ── 입력 ─────────────────────────────────────────────────
def load_evalset(path: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            for key in ("qid", "question", "gold", "qtype"):
                if key not in q:
                    raise ValueError(f"{path}:{ln} 필수 필드 누락: {key}")
            items.append(q)
    qids = [q["qid"] for q in items]
    if len(qids) != len(set(qids)):
        raise ValueError(f"{path}: qid 중복")
    return items


def repair_tail(out_path: Path) -> bool:
    """세션이 끊겨 마지막 줄이 반쯤 써진 경우 그 줄을 잘라낸다.
    (그대로 append하면 새 결과가 잘린 줄 뒤에 붙어 한 문항이 통째로 깨진다)"""
    if not out_path.exists() or out_path.stat().st_size == 0:
        return False
    data = out_path.read_bytes()
    if data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1  # 마지막 완전한 줄 끝 (없으면 0 → 파일 비움)
    with out_path.open("r+b") as f:
        f.truncate(cut)
    return True


def done_qids(out_path: Path, config: str, run: int) -> set[str]:
    done = set()
    if not out_path.exists():
        return done
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # 세션이 끊기며 잘린 마지막 줄 무시
            if r.get("config") == config and r.get("run") == run:
                done.add(r["qid"])
    return done


# ── 에이전트 선택 ────────────────────────────────────────
def build_agent(config: str, agent_kind: str):
    if config in BASELINES:
        try:
            import baselines
        except ImportError:
            sys.exit(f"[중단] {config}는 baselines.py가 필요합니다 (아직 미구현).")
        return getattr(baselines, config.lower()), FULL  # flags는 베이스라인에서 무시
    flags = ABLATIONS[config]
    if agent_kind == "dummy":
        from dummy_agent import DummyAgent
        return DummyAgent(), flags
    from graph import run_agent  # 설계 담당 구현
    return run_agent, flags


def set_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ── 메인 ─────────────────────────────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser(description="iss11 평가 러너")
    ap.add_argument("--config", required=True, choices=ALL_CONFIGS)
    ap.add_argument("--run", type=int, required=True, help="반복 번호 (1~3)")
    ap.add_argument("--agent", choices=["dummy", "graph"], default="dummy")
    ap.add_argument("--llm", choices=["none", "mock", "transformers"], default="none",
                    help="transformers면 모델 선로드 + 토큰 계수기 부착 + T4 확인")
    ap.add_argument("--evalset", default=DEFAULT_EVALSET)
    ap.add_argument("--corpus", default=None, help="chunks.jsonl이 있는 폴더 (없으면 내장 샘플)")
    ap.add_argument("--out", default=None, help="기본: results/{config}_run{run}.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N문항만 (스모크용)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-non-t4", action="store_true", help="T4 검사 생략 (측정값 보고 금지)")
    args = ap.parse_args(argv)

    # 설계 코드가 get_llm(os.environ.get("ISS11_LLM", "mock"))로 같은 모드를 쓰도록 알려준다
    os.environ["ISS11_LLM"] = "transformers" if args.llm == "transformers" else "mock"

    out_path = Path(args.out or f"results/{args.config}_run{args.run}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.resume:
        sys.exit(f"[중단] 출력 파일이 이미 있음: {out_path}\n  이어서 하려면 --resume, 새로 하려면 파일을 지우세요.")

    # 1) 환경 확인
    gpu = gpu_name()
    if args.llm == "transformers" and not args.allow_non_t4 and (gpu is None or "T4" not in gpu):
        sys.exit(f"[중단] T4가 아님: {gpu} — 이 실행은 폐기 대상입니다. 런타임을 다시 할당하세요.")

    # 2) 도구 인덱스 (코퍼스)
    import tools
    search_src = tools.init_search(args.corpus)
    corpus_file = str(Path(args.corpus) / "chunks.jsonl") if args.corpus else None

    # 3) 모델 선로드 + 계수기 (로드 시간은 측정에서 제외)
    counter = None
    if args.llm == "transformers":
        from contract import get_llm, get_transformers
        from llm_counter import attach_counter
        tok, model = get_transformers()
        counter = attach_counter(model, tok)
        get_llm("transformers")
    elif args.llm == "mock":
        from contract import get_llm
        get_llm("mock")

    set_seed(args.seed)
    agent, flags = build_agent(args.config, args.agent)
    env = env_info(args.evalset, corpus_file, extra={
        "agent": args.agent, "llm": args.llm, "search_source": search_src, "seed": args.seed})
    if env.get("dirty"):
        print("⚠️  커밋되지 않은 수정이 있습니다. 재현성을 위해 본 실험 전에는 커밋하세요.")

    items = load_evalset(args.evalset)
    if args.limit:
        items = items[:args.limit]
    if args.resume and repair_tail(out_path):
        print("⚠️  마지막 줄이 잘려 있어 제거했습니다 (중단된 문항은 다시 실행).")
    skip = done_qids(out_path, args.config, args.run) if args.resume else set()
    todo = [q for q in items if q["qid"] not in skip]
    print(f"[{args.config} run{args.run}] 전체 {len(items)} / 완료 {len(skip)} / 남음 {len(todo)}"
          f"  | GPU={gpu} commit={env['commit']} → {out_path}")

    # 4) 문항 루프
    with out_path.open("a", encoding="utf-8") as fout:
        for i, q in enumerate(todo, 1):
            if counter:
                counter.reset()
            error = None
            with VramMonitor() as vram:
                t0 = time.perf_counter()
                try:
                    res = agent(q["question"], flags)
                except Exception as ex:  # noqa: BLE001 — 한 문항 실패로 전체가 멈추지 않게
                    res, error = None, f"{type(ex).__name__}: {ex}"
                latency = time.perf_counter() - t0

            if res is not None:
                pred, abstained = res.answer, bool(res.abstained)
                route, escalated = res.route, bool(res.escalated)
                counts = counter.stats() if counter else {
                    "llm_calls": res.llm_calls, "in_tokens": res.in_tokens,
                    "out_tokens": res.out_tokens, "max_ctx_tokens": res.max_ctx_tokens}
                steps = len(res.steps)
            else:
                pred, abstained, route, escalated, steps = "", False, None, False, 0
                counts = counter.stats() if counter else {
                    "llm_calls": 0, "in_tokens": 0, "out_tokens": 0, "max_ctx_tokens": 0}

            # 실제 모델로 실행했는데 호출이 0회면 가짜 모델(mock)이 쓰인 것 → 측정값 무효로 표시
            # (단, 라우터 없이 바로 기권하는 경로는 없으므로 정상 실행이면 최소 1회는 호출된다)
            if counter and error is None and counts["llm_calls"] == 0:
                error = "LLM 호출 0회: 실제 모델이 쓰이지 않음 (ISS11_LLM / get_llm 경로 확인)"

            row = {
                "config": args.config, "run": args.run,
                "qid": q["qid"], "qtype": q["qtype"],
                "pred": pred, "gold": q["gold"],
                "correct": judge(pred, q["gold"], abstained, q["qtype"]) if error is None else False,
                "abstained": abstained,
                "route": route, "route_gold": q.get("route_gold"), "escalated": escalated,
                **counts,
                "count_source": "counter" if counter else "agent",
                "steps": steps,
                "latency_sec": round(latency, 4),
                "peak_vram_mb": vram.peak_mb, "peak_torch_mb": vram.peak_torch_mb,
                "error": error,
                "env": env,
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            os.fsync(fout.fileno())

            mark = "⚠️ ERR" if error else ("✅" if row["correct"] else "❌")
            print(f"  {i:>3}/{len(todo)} {q['qid']} {mark} calls={counts['llm_calls']} "
                  f"{latency:.2f}s" + (f"  {error}" if error else ""))

    print("완료")


if __name__ == "__main__":
    main()
