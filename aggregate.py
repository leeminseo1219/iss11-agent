# aggregate.py — 결과 JSONL → 보고 표(계획서 §11) + 보고 문장(§3.4) 자동 생성 (실험 담당)
#
# 사용:
#   python aggregate.py                                  # results/*.jsonl
#   python aggregate.py --dir "/content/drive/MyDrive/iss11_results" --out report
#
# 산출물 (--out 폴더):
#   summary.md         §11 표(3회 평균 ± 표준편차) + 유형별 정확도 + 보고 문장 + 경고
#   summary_runs.csv   구성×회차별 원값 (보고서 담당이 그래프 그릴 때 사용)
#
# 정확도 정의
#   정확도      = 답이 있는 문항(unanswerable 제외) 중 정답 비율
#   기권 정답률  = 답할 수 없음 문항 중 올바르게 기권한 비율
#   전체 정확도  = 전 문항 기준 (참고)

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

CONFIG_ORDER = ["P0", "P1", "M", "M-router", "M-early", "M-gate", "M-trunc"]
QTYPES = ["fact", "multihop", "calc", "unanswerable"]


# ── 읽기 ─────────────────────────────────────────────────
def load_rows(result_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(result_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # 잘린 줄
    return rows


def dedup(rows: list[dict]) -> list[dict]:
    """같은 (config, run, qid)가 여러 번 있으면 마지막 것만 사용"""
    seen = {}
    for r in rows:
        seen[(r["config"], r["run"], r["qid"])] = r
    return list(seen.values())


# ── 회차 단위 지표 ───────────────────────────────────────
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _max(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def run_metrics(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["qtype"] != "unanswerable"]
    una = [r for r in rows if r["qtype"] == "unanswerable"]
    routed = [r for r in rows if r.get("route") and r.get("route_gold")]
    m = {
        "n": len(rows),
        "acc": _mean([r["correct"] for r in ans]),
        "abstain_acc": _mean([r["correct"] for r in una]),
        "acc_all": _mean([r["correct"] for r in rows]),
        "calls": _mean([r["llm_calls"] for r in rows]),
        "in_tok": _mean([r["in_tokens"] for r in rows]),
        "out_tok": _mean([r["out_tokens"] for r in rows]),
        "sec": _mean([r["latency_sec"] for r in rows]),
        "vram_mb": _max([r.get("peak_vram_mb") for r in rows]),
        "ctx": _max([r["max_ctx_tokens"] for r in rows]),
        "router_acc": _mean([r["route"] == r["route_gold"] for r in routed]) if routed else None,
        "escalated": _mean([r.get("escalated", False) for r in rows]),
        "errors": sum(1 for r in rows if r.get("error")),
    }
    for t in QTYPES:
        m[f"acc_{t}"] = _mean([r["correct"] for r in rows if r["qtype"] == t])
    return m


def mean_std(values: list):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


# ── 검사 ─────────────────────────────────────────────────
def sanity_warnings(rows: list[dict], by_cfg_run: dict) -> list[str]:
    w = []
    gpus = {r["env"].get("gpu") for r in rows}
    if any(g is None or "T4" not in str(g) for g in gpus):
        w.append(f"T4가 아닌 GPU 기록 있음: {gpus} → 해당 실행은 시간·VRAM 보고 불가")
    ev = {r["env"].get("evalset_sha256") for r in rows}
    if len(ev) > 1:
        w.append(f"평가 세트 해시가 구성마다 다름 ({len(ev)}종) → 비교 무효 위험")
    co = {r["env"].get("corpus_sha256") for r in rows}
    if len(co) > 1:
        w.append(f"코퍼스 해시가 구성마다 다름 ({len(co)}종) → 비교 무효 위험")
    commits = {r["env"].get("commit") for r in rows}
    if len(commits) > 1:
        w.append(f"커밋이 여러 개 섞임: {sorted(c or '?' for c in commits)} (의도한 것인지 확인)")
    if any(r["env"].get("dirty") for r in rows):
        w.append("커밋되지 않은 수정 상태로 실행된 결과 있음 → 재현성 증빙 약화")
    sizes = {k: len(v) for k, v in by_cfg_run.items()}
    if len(set(sizes.values())) > 1:
        w.append(f"구성·회차마다 문항 수가 다름: { {f'{c} run{r}': n for (c, r), n in sizes.items()} }")
    runs = defaultdict(set)
    for c, r in by_cfg_run:
        runs[c].add(r)
    for c, rs in runs.items():
        if len(rs) < 3:
            w.append(f"{c}: 회차 {sorted(rs)}만 있음 (3회 필요)")
    for c in CONFIG_ORDER:
        if c not in runs:
            w.append(f"{c}: 결과 없음")
    errs = sum(1 for r in rows if r.get("error"))
    if errs:
        w.append(f"실행 오류 문항 {errs}개 (error 필드 확인)")
    return w


# ── 출력 ─────────────────────────────────────────────────
def fmt(v, kind, std=None):
    if v is None:
        return "–"
    if kind == "pct":
        s = f"{v*100:.1f}%"
        return s + (f" ±{std*100:.1f}" if std else "")
    if kind == "gb":
        s = f"{v/1024:.2f}"
        return s + (f" ±{std/1024:.2f}" if std else "")
    if kind == "int":
        return f"{v:,.0f}" + (f" ±{std:,.0f}" if std else "")
    s = f"{v:.2f}"
    return s + (f" ±{std:.2f}" if std else "")


def build_report(rows: list[dict]) -> tuple[str, list[dict]]:
    by_cfg_run = defaultdict(list)
    for r in rows:
        by_cfg_run[(r["config"], r["run"])].append(r)

    per_run = {k: run_metrics(v) for k, v in by_cfg_run.items()}
    configs = [c for c in CONFIG_ORDER if any(k[0] == c for k in per_run)]
    configs += sorted({k[0] for k in per_run} - set(configs))

    agg = {}
    for c in configs:
        ms = [m for (cc, _), m in per_run.items() if cc == c]
        agg[c] = {key: mean_std([m[key] for m in ms]) for key in ms[0] if key != "n"}
        agg[c]["runs"] = len(ms)

    L = ["# 결과 요약", "",
         "값은 회차 평균 ± 표준편차. 정확도는 답이 있는 문항 기준, 기권 정답률은 답할 수 없음 문항 기준.", "",
         "| 구성 | 회차 | 정확도 | 기권 정답률 | 호출/문항 | 토큰 in·out | 초/문항 | 최대 VRAM(GB) | 최대 컨텍스트 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in configs:
        a = agg[c]
        L.append(f"| {c} | {a['runs']} | {fmt(a['acc'][0], 'pct', a['acc'][1])} "
                 f"| {fmt(a['abstain_acc'][0], 'pct', a['abstain_acc'][1])} "
                 f"| {fmt(a['calls'][0], 'f', a['calls'][1])} "
                 f"| {fmt(a['in_tok'][0], 'int')} · {fmt(a['out_tok'][0], 'int')} "
                 f"| {fmt(a['sec'][0], 'f', a['sec'][1])} "
                 f"| {fmt(a['vram_mb'][0], 'gb', a['vram_mb'][1])} "
                 f"| {fmt(a['ctx'][0], 'int')} |")

    L += ["", "## 유형별 정확도", "",
          "| 구성 | 사실형 | 다중 추론형 | 계산형 | 답할 수 없음 | 전체 | 라우터 정확도 | 승격률 |",
          "|---|---|---|---|---|---|---|---|"]
    for c in configs:
        a = agg[c]
        L.append(f"| {c} | " + " | ".join(fmt(a[f'acc_{t}'][0], 'pct') for t in QTYPES)
                 + f" | {fmt(a['acc_all'][0], 'pct')} | {fmt(a['router_acc'][0], 'pct')} "
                 f"| {fmt(a['escalated'][0], 'pct')} |")

    L += ["", "## 보고 문장 (P1 대비)", ""]
    if "P1" in agg:
        p1 = agg["P1"]
        for c in [c for c in configs if c.startswith("M")]:
            a = agg[c]
            parts = []
            if a["acc"][0] is not None and p1["acc"][0] is not None:
                parts.append(f"정확도 {(a['acc'][0]-p1['acc'][0])*100:+.1f}%p")
            if a["calls"][0] and p1["calls"][0]:
                parts.append(f"호출 수 ×{a['calls'][0]/p1['calls'][0]:.2f}")
            if a["sec"][0] and p1["sec"][0]:
                parts.append(f"추론 시간 ×{a['sec'][0]/p1['sec'][0]:.2f}")
            if a["vram_mb"][0]:
                parts.append(f"최대 VRAM {a['vram_mb'][0]/1024:.1f} GB")
            L.append(f"- **{c}**: P1 대비 " + ", ".join(parts))
        L.append("")
        L.append("목표치: 정확도 +6~10%p · 호출 수 ×0.5 · 추론 시간 ×0.5")
    else:
        L.append("P1 결과가 없어 보고 문장을 만들 수 없음.")

    warns = sanity_warnings(rows, by_cfg_run)
    L += ["", "## 점검 경고", ""] + ([f"- ⚠️ {w}" for w in warns] or ["- 없음 ✅"])

    csv_rows = []
    for (c, r), m in sorted(per_run.items(), key=lambda kv: (configs.index(kv[0][0]), kv[0][1])):
        csv_rows.append({"config": c, "run": r, **{k: (round(v, 6) if isinstance(v, float) else v)
                                                    for k, v in m.items()}})
    return "\n".join(L) + "\n", csv_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="결과 집계")
    ap.add_argument("--dir", default="results", help="결과 JSONL 폴더")
    ap.add_argument("--out", default="report", help="산출물 폴더")
    args = ap.parse_args(argv)

    rows = dedup(load_rows(Path(args.dir)))
    if not rows:
        raise SystemExit(f"[중단] {args.dir}에 결과가 없습니다.")
    md, csv_rows = build_report(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(md, encoding="utf-8")
    with (out / "summary_runs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(md)
    print(f"→ {out / 'summary.md'}, {out / 'summary_runs.csv'}")


if __name__ == "__main__":
    main()
