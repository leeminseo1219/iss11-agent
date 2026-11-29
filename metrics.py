# metrics.py — 시간·VRAM 계측과 환경 로그 (실험 담당)
#
#  - VramMonitor: 별도 스레드에서 nvidia-smi 1초 폴링 → 문항별 최대 VRAM(MB)
#                 torch.cuda.max_memory_allocated()도 병기
#  - env_info:    GPU 이름, 커밋 해시, 코퍼스·평가 세트 SHA256, 패키지 버전
#  - GPU가 없는 환경(로컬 PC)에서는 VRAM 값을 None으로 기록하고 오류 없이 동작

from __future__ import annotations

import hashlib
import importlib.metadata as md
import platform
import shutil
import subprocess
import threading
from pathlib import Path


def gpu_name() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], timeout=10)
        return out.decode().strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        return None


def _nvidia_used_mb() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=5)
        return int(out.decode().strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


class VramMonitor:
    """with VramMonitor() as m: ... → m.peak_mb (nvidia-smi), m.peak_torch_mb"""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.enabled = shutil.which("nvidia-smi") is not None
        self.peak_mb: int | None = None
        self.peak_torch_mb: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self):
        while not self._stop.is_set():
            v = _nvidia_used_mb()
            if v is not None:
                self.peak_mb = v if self.peak_mb is None else max(self.peak_mb, v)
            self._stop.wait(self.interval)

    def __enter__(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        if self.enabled:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread:
            self._stop.set()
            self._thread.join(timeout=5)
            v = _nvidia_used_mb()  # 종료 시점 1회 추가 측정 (1초 미만 문항 대비)
            if v is not None:
                self.peak_mb = v if self.peak_mb is None else max(self.peak_mb, v)
        try:
            import torch
            if torch.cuda.is_available():
                self.peak_torch_mb = int(torch.cuda.max_memory_allocated() / 1024**2)
        except ImportError:
            pass
        return False


def sha256_file(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(repo_dir: str | Path = ".") -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=10)
        return out.decode().strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty(repo_dir: str | Path = ".") -> bool | None:
    """커밋 안 된 수정이 있으면 True → 재현성 경고용"""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL, timeout=10)
        return bool(out.decode().strip())
    except Exception:  # noqa: BLE001
        return None


def _ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def env_info(evalset_path=None, corpus_file=None, extra: dict | None = None) -> dict:
    info = {
        "gpu": gpu_name(),
        "commit": git_commit(),
        "dirty": git_dirty(),
        "corpus_sha256": sha256_file(corpus_file),
        "evalset_sha256": sha256_file(evalset_path),
        "python": platform.python_version(),
        "torch": _ver("torch"),
        "transformers": _ver("transformers"),
        "bitsandbytes": _ver("bitsandbytes"),
    }
    if extra:
        info.update(extra)
    return info
