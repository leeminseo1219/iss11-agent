# test_corpus.py — prepare_corpus.py 로직 테스트 (오프라인: 가짜 위키 덤프 + 즉석 토크나이저)
# 실행: python test_corpus.py      필요: pip install tokenizers
import json
import random
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers

import prepare_corpus as pc
import tools


def check(name, cond):
    assert cond, f"[실패] {name}"
    print(f"  ✅ {name}")


rng = random.Random(1)
SYL = "가나다라마바사아자차카타파하서울한강부산광복절한글목성산강도시역사문화"


def para(n):
    return " ".join(" ".join("".join(rng.choice(SYL) for _ in range(rng.randint(2, 5)))
                             for _ in range(rng.randint(6, 18))) + "." for _ in range(n))


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    arts = [{"id": str(1000 + i), "title": f"문서{i}", "text": para(rng.randint(5, 120))} for i in range(1500)]
    arts += [{"id": "9001", "title": "목성", "text": "목성은 태양계에서 가장 큰 행성이다. " + para(40)},
             {"id": "9002", "title": "서울특별시", "text": "서울특별시는 대한민국의 수도이다. " + para(40)}]
    for name, order in (("a", arts), ("b", sorted(arts, key=lambda _: rng.random()))):
        with (d / f"dump_{name}.jsonl").open("w", encoding="utf-8") as f:
            for a in order:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
    tk = Tokenizer(models.BPE(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator((a["text"] for a in arts), trainers.BpeTrainer(vocab_size=800, special_tokens=["[UNK]"]))
    tk.save(str(d / "tok.json"))

    ev = d / "ev.jsonl"
    ev.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
        {"qid": "q1", "question": "?", "gold": "목성", "qtype": "fact", "source": "https://ko.wikipedia.org/wiki/%EB%AA%A9%EC%84%B1"},
        {"qid": "q2", "question": "?", "gold": "서울", "qtype": "fact", "source": "서울특별시 (위키백과)"},
        {"qid": "q3", "question": "?", "gold": "x", "qtype": "fact", "source": "없는문서"},
        {"qid": "q4", "question": "?", "gold": "답할 수 없음", "qtype": "unanswerable", "source": ""},
    ]), encoding="utf-8")

    print("── source 제목 정규화 ──")
    check("URL → 제목", pc.title_from_source("https://ko.wikipedia.org/wiki/%EB%AA%A9%EC%84%B1") == "목성")
    check("'(위키백과)' 제거", pc.title_from_source("서울특별시 (위키백과)") == "서울특별시")
    check("빈 값 → None", pc.title_from_source("") is None)

    print("── 코퍼스 생성 ──")
    common = ["--evalset", str(ev), "--tokenizer-file", str(d / "tok.json"), "--docs", "40"]
    pc.main(["--out", str(d / "c_a"), "--local-dump", str(d / "dump_a.jsonl")] + common)
    pc.main(["--out", str(d / "c_b"), "--local-dump", str(d / "dump_b.jsonl")] + common)
    ma = json.loads((d / "c_a" / "manifest.json").read_text(encoding="utf-8"))
    mb = json.loads((d / "c_b" / "manifest.json").read_text(encoding="utf-8"))
    check("원문 순서가 달라도 해시 동일 (결정론)", ma["chunks_sha256"] == mb["chunks_sha256"])
    check("문서 수 = 목표 (누락 source는 방해 문서로 채움)", ma["docs"] == 40)
    check("source 문서 포함", {"목성", "서울특별시"} <= set(ma["doc_titles"]))
    check("누락 source 보고", ma["missing_sources"] == ["없는문서"])
    check("청크 최대 400토큰", ma["chunk_tokens"]["max_seen"] <= 400)

    print("── tools.search 연동 ──")
    tools.init_search(str(d / "c_a"))
    r = tools.search("태양계에서 가장 큰 행성")
    check("source 문서 청크가 검색됨", r and r[0]["text"].startswith("목성"))
    tools.init_search(None)

print("\n🎉 test_corpus.py 전체 통과")
