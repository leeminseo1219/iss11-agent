# prepare_corpus.py — 로컬 검색 코퍼스 생성 (실험 담당)
#
# 결정론적으로 코퍼스를 만들고 SHA256을 출력한다. 팀원은 각자 실행해 해시 한 줄만 대조한다(파일 미전송).
#
# 원문:  위키백과 한국어 고정 스냅샷 (Hugging Face: wikimedia/wikipedia, 20231101.ko)
#        → 실시간 위키백과와 달리 문서가 바뀌지 않아 누가 돌려도 같은 결과
# 문서:  평가 세트 source 열의 문서 전부 + 해시 기반 무작위 방해 문서 → 총 --docs건 (기본 400)
# 청킹:  Qwen 토크나이저 기준, 문장 단위로 묶어 300~400토큰, 오버랩 50토큰 (교란 변수 통제)
# 출력:  <out>/chunks.jsonl   {"doc_id", "title", "text", "is_source"}  ← tools.search가 읽는 형식
#        <out>/manifest.json  설정·문서 목록·누락 source·해시
#
# 사용:
#   python prepare_corpus.py --out corpus                         # 평가 세트 기본: data/evalset.jsonl
#   python prepare_corpus.py --out corpus --evalset data/evalset_sample.jsonl
#   python prepare_corpus.py --check-sources --evalset data/evalset.jsonl   # source 제목 검사만
#   python prepare_corpus.py --find 팔만대장경 소련                          # 문서 제목 후보 찾기
#   python prepare_corpus.py --peek 소련 "한국 전쟁"                         # 제목 존재 확인 + 첫머리
#
# 필요 패키지: pip install datasets tokenizers
# 네트워크: 최초 1회 스냅샷(약 1GB)·토크나이저 다운로드만 사용. 에이전트 도구는 네트워크를 쓰지 않는다.

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

# ── 고정 설정 (바꾸면 해시가 달라지므로 팀 합의 후에만 변경) ──────────────
SNAPSHOT_REPO = "wikimedia/wikipedia"
SNAPSHOT_CONFIG = "20231101.ko"
TOKENIZER_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DOCS = 400
CHUNK_MIN, CHUNK_MAX, OVERLAP = 300, 400, 50
DISTRACTOR_MIN_CHARS, DISTRACTOR_MAX_CHARS = 800, 20000
SEED = "iss11-corpus-v1"

# 평가 세트 source 표기 → 스냅샷의 실제 문서 제목 (평가 세트는 수정하지 않고 여기서 맞춘다)
# 2026-11-29 --peek/--find로 스냅샷에서 직접 확인한 제목. 한 표기가 문서 여러 개로 갈 수 있다.
SOURCE_ALIASES: dict[str, list[str]] = {
    "팔만대장경": ["고려대장경", "해인사"],
    "경제 협력 개발 기구": ["경제협력개발기구"],
    "소비에트 연방": ["소련"],
    "세종 (조선)": ["세종"],
    "6·25 전쟁": ["6.25 전쟁"],
    "한강 (작가)": ["한강 (소설가)"],
    "채식주의자": ["채식주의자 (소설)"],
    "2002 FIFA 월드컵": ["2002년 FIFA 월드컵"],
    "대한민국의 국제 연합 가입": ["유엔 안전 보장 이사회 결의 제702호", "유엔"],
    "대조영": ["고왕"],
}


# ── source 제목 정규화 ───────────────────────────────────────────────────
def title_from_source(src: str) -> str | None:
    """'서울특별시', '서울특별시 (위키백과)', 'https://ko.wikipedia.org/wiki/서울특별시' → '서울특별시'"""
    if not src or not str(src).strip():
        return None
    s = str(src).strip()
    if s.startswith("http"):
        path = urlparse(s).path
        if "/wiki/" in path:
            s = unquote(path.split("/wiki/", 1)[1])
        s = s.replace("_", " ")
    s = re.sub(r"\s*\((?:한국어\s*)?위키백과\)\s*$", "", s)
    s = re.sub(r"\s*-\s*(?:한국어\s*)?위키백과.*$", "", s)
    return s.strip() or None


def load_source_titles(evalset: str | None) -> list[str]:
    if not evalset or not Path(evalset).exists():
        return []
    titles = []
    with open(evalset, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            q = json.loads(line)
            srcs = q.get("source") or []
            parts = []
            for s in (srcs if isinstance(srcs, list) else [srcs]):
                parts.extend(str(s).split(";"))  # "A (위키백과); B (위키백과)" → 문서 2개
            for s in parts:
                t = title_from_source(s)
                if not t:
                    continue
                for real in SOURCE_ALIASES.get(t, [t]):
                    if real not in titles:
                        titles.append(real)
    return titles


# ── 원문 순회 ────────────────────────────────────────────────────────────
def iter_articles(local_dump: str | None):
    """(id, title, text) 순회. local_dump(jsonl)가 있으면 그것을, 없으면 HF 스냅샷 스트리밍."""
    if local_dump:
        with open(local_dump, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    a = json.loads(line)
                    yield str(a["id"]), a["title"], a["text"]
        return
    from datasets import load_dataset
    ds = load_dataset(SNAPSHOT_REPO, SNAPSHOT_CONFIG, split="train", streaming=True)
    for a in ds:
        yield str(a["id"]), a["title"], a["text"]


def _rank_key(article_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{article_id}".encode()).hexdigest()


def select_documents(source_titles: list[str], n_docs: int, local_dump: str | None):
    """source 문서 전부 + 해시 순위 상위 방해 문서. 순회 순서와 무관하게 같은 결과."""
    wanted = set(source_titles)
    found: dict[str, tuple[str, str, str]] = {}
    n_distract = n_docs  # 넉넉히 유지했다가, 찾은 source 수만큼 빼고 자른다 (누락분은 방해 문서로 채움)
    heap: list[tuple[int, str, str, str]] = []  # (-해시값, id, title, text): 루트가 가장 큰 해시
    seen = 0
    t0 = time.time()
    for aid, title, text in iter_articles(local_dump):
        seen += 1
        if seen % 100000 == 0:
            print(f"  … {seen:,}건 확인 ({time.time()-t0:.0f}s)", flush=True)
        if title in wanted:
            if title not in found:
                found[title] = (aid, title, text)
            continue
        if not (DISTRACTOR_MIN_CHARS <= len(text) <= DISTRACTOR_MAX_CHARS):
            continue
        if not n_distract:
            continue
        item = (-int(_rank_key(aid), 16), aid, title, text)  # 해시가 작은 문서 n_distract개를 유지
        if len(heap) < n_distract:
            heapq.heappush(heap, item)
        elif item[0] > heap[0][0]:
            heapq.heapreplace(heap, item)
    sources = [found[t] for t in source_titles if t in found]
    distractors = sorted(((-k, a, t, x) for k, a, t, x in heap), key=lambda z: z[0])
    distractors = distractors[:max(0, n_docs - len(sources))]
    missing = [t for t in source_titles if t not in found]
    docs = [(a, t, x, True) for a, t, x in sources] + [(a, t, x, False) for _, a, t, x in distractors]
    return docs, missing, seen


def find_titles(keywords: list[str], local_dump: str | None, per_kw: int = 8) -> None:
    """제목에 키워드가 들어간 문서 + 본문 첫머리에 키워드가 나오는 문서를 후보로 보여준다."""
    in_title = {k: [] for k in keywords}
    in_lead = {k: [] for k in keywords}
    for _, title, text in iter_articles(local_dump):
        lead = text[:200]
        for k in keywords:
            if k in title:
                in_title[k].append(title)
            elif k in lead:
                in_lead[k].append(title)
    for k in keywords:
        print(f"\n[{k}]")
        t = sorted(in_title[k], key=lambda s: (len(s), s))[:per_kw]
        l = sorted(in_lead[k], key=lambda s: (len(s), s))[:per_kw]
        print("  제목에 포함:", ", ".join(t) if t else "(없음)")
        print("  본문 첫머리에 등장:", ", ".join(l) if l else "(없음)")



def peek_titles(titles: list[str], local_dump: str | None, n_chars: int = 120) -> None:
    """정확히 그 제목인 문서가 있는지와 본문 첫머리를 보여준다."""
    want = set(titles)
    found = {}
    for _, title, text in iter_articles(local_dump):
        if title in want and title not in found:
            found[title] = " ".join(text[:n_chars].split())
            if len(found) == len(want):
                break
    for t in titles:
        print(f"\n[{t}]  " + (f"✅ {found[t]}…" if t in found else "❌ 없음"))

# ── 청킹 ─────────────────────────────────────────────────────────────────
_SENT_RE = re.compile(r"(?<=[.!?。])\s+|\n+")


def load_tokenizer(tokenizer_file: str | None):
    from tokenizers import Tokenizer
    if tokenizer_file:
        return Tokenizer.from_file(tokenizer_file)
    return Tokenizer.from_pretrained(TOKENIZER_ID)


def _ntok(tok, s: str) -> int:
    return len(tok.encode(s, add_special_tokens=False).ids)


def _split_long(tok, sent: str) -> list[str]:
    """CHUNK_MAX보다 긴 한 문장은 글자 단위로 이분해서 자른다 (드묾)."""
    if _ntok(tok, sent) <= CHUNK_MAX:
        return [sent]
    mid = len(sent) // 2
    return _split_long(tok, sent[:mid]) + _split_long(tok, sent[mid:])


def chunk_text(tok, text: str) -> list[str]:
    sents = []
    for s in _SENT_RE.split(text):
        s = s.strip()
        if s:
            sents.extend(_split_long(tok, s))
    lens = [_ntok(tok, s) for s in sents]

    chunks, i, n = [], 0, len(sents)
    while i < n:
        # 문장을 하나씩 붙이되, 이어 붙인 실제 문자열의 토큰 수로 상한을 검사한다
        # (BPE는 문장별 토큰 수의 합과 이어 붙인 문자열의 토큰 수가 다를 수 있음)
        j = i + 1
        while j < n and _ntok(tok, " ".join(sents[i:j + 1])) <= CHUNK_MAX:
            j += 1
        chunks.append(" ".join(sents[i:j]))
        if j >= n:
            break
        # 오버랩: 끝에서부터 OVERLAP 토큰 이상이 되도록 문장을 되돌아가 다음 청크 시작점으로
        k, back = j, 0
        while k > i + 1 and back < OVERLAP:
            k -= 1
            back += lens[k]
        i = k if k > i else j
    # 마지막 청크가 너무 짧으면 앞 청크에 붙이지 않고 그대로 둔다 (문서 끝)
    return chunks


# ── 메인 ─────────────────────────────────────────────────────────────────
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="iss11 코퍼스 생성")
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--evalset", default="data/evalset.jsonl")
    ap.add_argument("--docs", type=int, default=DEFAULT_DOCS)
    ap.add_argument("--check-sources", action="store_true", help="source 제목이 스냅샷에 있는지만 검사")
    ap.add_argument("--find", nargs="+", default=None, metavar="키워드",
                    help="스냅샷에서 키워드가 들어간 문서 제목 후보 찾기 (source 제목 고칠 때)")
    ap.add_argument("--peek", nargs="+", default=None, metavar="제목",
                    help="정확한 제목의 문서가 있는지 + 본문 첫머리 보기")
    ap.add_argument("--local-dump", default=None, help="(테스트용) {id,title,text} jsonl")
    ap.add_argument("--tokenizer-file", default=None, help="(테스트용) tokenizer.json 경로")
    args = ap.parse_args(argv)

    if args.find:
        find_titles(args.find, args.local_dump)
        return
    if args.peek:
        peek_titles(args.peek, args.local_dump)
        return

    if not Path(args.evalset).exists():
        print(f"⚠️  평가 세트 없음: {args.evalset} → source 없이 방해 문서만으로 생성합니다.")
    titles = load_source_titles(args.evalset)
    print(f"source 문서 {len(titles)}건, 목표 문서 {args.docs}건, 스냅샷 {SNAPSHOT_REPO}/{SNAPSHOT_CONFIG}")
    if len(titles) > args.docs:
        sys.exit(f"[중단] source 문서({len(titles)})가 목표 문서 수({args.docs})보다 많습니다.")

    docs, missing, seen = select_documents(titles, args.docs, args.local_dump)
    print(f"원문 {seen:,}건 확인 → source {sum(d[3] for d in docs)}건 + 방해 {sum(not d[3] for d in docs)}건")
    if missing:
        print(f"⚠️  스냅샷에서 못 찾은 source {len(missing)}건 (제목 표기를 위키백과 문서 제목과 똑같이 맞춰야 함):")
        for t in missing:
            print(f"     - {t}")
    if args.check_sources:
        sys.exit(1 if missing else 0)

    tok = load_tokenizer(args.tokenizer_file)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks_path = out / "chunks.jsonl"
    n_chunks, tok_lens = 0, []
    with chunks_path.open("w", encoding="utf-8", newline="\n") as f:
        for aid, title, text, is_src in docs:
            for ci, ch in enumerate(chunk_text(tok, text)):
                body = f"{title}\n{ch}"
                tok_lens.append(_ntok(tok, ch))
                f.write(json.dumps({"doc_id": f"w{aid}_c{ci:03d}", "title": title, "text": body,
                                    "is_source": is_src}, ensure_ascii=False, sort_keys=True) + "\n")
                n_chunks += 1

    digest = sha256_file(chunks_path)
    manifest = {
        "snapshot": f"{SNAPSHOT_REPO}/{SNAPSHOT_CONFIG}" if not args.local_dump else f"local:{args.local_dump}",
        "tokenizer": TOKENIZER_ID if not args.tokenizer_file else f"local:{args.tokenizer_file}",
        "seed": SEED, "docs": len(docs), "chunks": n_chunks,
        "chunk_tokens": {"min_target": CHUNK_MIN, "max": CHUNK_MAX, "overlap": OVERLAP,
                         "avg": round(sum(tok_lens) / len(tok_lens), 1) if tok_lens else 0,
                         "max_seen": max(tok_lens) if tok_lens else 0},
        "source_titles": titles, "missing_sources": missing,
        "source_aliases": SOURCE_ALIASES,
        "doc_titles": [d[1] for d in docs],
        "chunks_sha256": digest,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n문서 {len(docs)}건 → 청크 {n_chunks}개 (평균 {manifest['chunk_tokens']['avg']}토큰, "
          f"최대 {manifest['chunk_tokens']['max_seen']}토큰)")
    print(f"출력: {chunks_path}")
    print(f"CORPUS_SHA256 = {digest}")
    if missing:
        print("⚠️  누락된 source가 있습니다. 평가 세트 업로드 전에 제목을 고쳐야 합니다.")


if __name__ == "__main__":
    main()
