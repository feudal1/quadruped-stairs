"""仿真录像不要写在 E 盘。写到 H:\\video（没有 H 就用 G:\\video）。

同一目录里的 mp4 合计超过 8 GB 时，按修改时间删最旧的，直到低于上限。
策略 JSON、日志不删。
"""
from __future__ import annotations

from pathlib import Path

CAP_BYTES = 8 * 1024 ** 3
ROOTS = (Path(r"H:\video"), Path(r"G:\video"))
PROJECT = Path(__file__).resolve().parents[1].name


def sink_root() -> Path:
    for root in ROOTS:
        drive = Path(root.drive + "\\")
        if drive.exists():
            root.mkdir(parents=True, exist_ok=True)
            return root
    raise RuntimeError("H: 和 G: 都不在，拒绝把录像写到 E 盘")


def place_video(path: str | Path) -> str:
    src = Path(path)
    if not src.is_absolute():
        src = Path.cwd() / src
    if src.drive.upper() in {"H:", "G:"}:
        dest = src
    else:
        dest = sink_root() / PROJECT / (src.parent.name or "misc") / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    prune_videos(dest.parent, keep=dest)
    if dest != src:
        print(f"video_sink: {src} -> {dest}")
    return str(dest)


def prune_videos(directory: Path, keep: Path, cap: int = CAP_BYTES) -> None:
    vids = [p for p in directory.glob("*.mp4") if p.is_file()]
    total = sum(p.stat().st_size for p in vids)
    if total <= cap:
        return
    keep_resolved = keep.resolve()
    for p in sorted(vids, key=lambda item: item.stat().st_mtime):
        if total <= cap:
            break
        if p.resolve() == keep_resolved:
            continue
        size = p.stat().st_size
        p.unlink()
        total -= size
        print(f"video_sink: 删除旧录像 {p.name}，目录剩余 {total / 1024 ** 3:.2f} GB")
