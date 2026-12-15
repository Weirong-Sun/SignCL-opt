"""把验证集或测试集的 RGB 变成束搜索可用的近邻德文词。

不改微调。画面翻译仍由 SignCL 原来的 RGB 编码器完成。
本脚本只做推理前的准备，分两步：

1. 关键点。调用 hand_lr_recon 里同一套 MediaPipe 提取和双手补齐。
   MediaPipe 在 /data2/wsun/hand_lr_recon/concept_map_pack/.venv。
2. 编码和检索。用 slot5 的流编码器得到 128 维，在训练集 z_stream 里找近邻，
   从 labels.train 的德文里留下反复出现的词。

用法（在 examples/GFSLT-VLP 下，用 SignCL 的 Python）：

    /opt/conda/envs/SignCL-opt-38/bin/python tools/prepare_stream_neighbor_bias.py --split dev
    /opt/conda/envs/SignCL-opt-38/bin/python tools/prepare_stream_neighbor_bias.py --split test

先看一条视频是否走通：

    /opt/conda/envs/SignCL-opt-38/bin/python tools/prepare_stream_neighbor_bias.py --split dev --limit 1
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

MEDIAPIPE_PYTHON = Path("/data2/wsun/hand_lr_recon/concept_map_pack/.venv/bin/python")
KP_PACK = Path("/data2/wsun/hand_lr_recon/concept_q_pipeline_pack")
SLOT5 = Path("/data2/wsun/slot5_stream_20261126")
STREAM_NPZ = SLOT5 / "out" / "gfslt_stream_vectors_translation.npz"
# 查询向量必须用写出这份 npz 的同一套权重，不能再用 gloss 那一轮。
STREAM_CKPT = SLOT5 / "out" / "triplet_frame_stream_slot_knn_translation_last.pt"
RGB_ROOT = Path(
    "/data2/wsun/datasets/PHOENIX-2014-T-release-v3/PHOENIX-2014-T/features/fullFrame-210x260px"
)
TRAIN_LABELS = Path("/data2/wsun/datasets/phoenix_labels/labels.train")
KP_ROOT = Path("/data2/wsun/datasets/mediaPipe_phoenix_eval")
BIAS_ROOT = Path("/data2/wsun/SignCL-main/examples/GFSLT-VLP/out/stream_neighbor_bias")

# 几乎每句都有的词不拿来加分。
STOPWORDS = {
    "und", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer",
    "einem", "einen", "in", "im", "zu", "zum", "zur", "auf", "mit", "von",
    "ist", "sind", "für", "fur", "an", "am", "es", "sie", "er", "nicht",
    "auch", "wie", "bei", "nach", "vor", "über", "uber", "aus", "durch",
    "um", "als", "oder", "sich", "wir", "wird", "werden", "hat", "haben",
    "ein", "heute", "nun",
}
NEIGHBORS = 8
# 至少在两条近邻译文里出现，才算高置信度词槽。
MIN_COUNT = 2


def list_clips(image_root: Path, limit: int) -> list[str]:
    seqs = sorted(p.name for p in image_root.iterdir() if p.is_dir())
    if not seqs:
        raise SystemExit(f"没有视频文件夹: {image_root}")
    if limit > 0:
        seqs = seqs[:limit]
    return seqs


def run_keypoints(split: str, limit: int, workers: int, seqs=None) -> Path:
    sys.path.insert(0, str(KP_PACK))
    from extract_orig_1000_kp import _worker
    from fill_two_hands_temporal import process_clip

    image_root = RGB_ROOT / split
    if seqs is None:
        seqs = list_clips(image_root, limit)
    raw_dir = KP_ROOT / split / "video"
    filled_dir = KP_ROOT / split / "twoHands_videos"
    raw_dir.mkdir(parents=True, exist_ok=True)
    filled_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(workers, len(seqs)))
    shards = [seqs[i::n_workers] for i in range(n_workers)]
    shards = [shard for shard in shards if shard]
    print(f"关键点 split={split} clips={len(seqs)} workers={len(shards)} raw={raw_dir}", flush=True)
    if len(shards) == 1:
        print(_worker((0, shards[0], str(image_root), str(raw_dir))), flush=True)
    else:
        from multiprocessing import get_context
        payloads = [(i, shard, str(image_root), str(raw_dir)) for i, shard in enumerate(shards)]
        with get_context("spawn").Pool(len(payloads)) as pool:
            for result in pool.map(_worker, payloads):
                print(result, flush=True)

    filled = 0
    for seq in seqs:
        src = raw_dir / f"{seq}.npz"
        dst = filled_dir / f"{seq}.npz"
        if not src.is_file():
            print(f"缺少原始关键点，跳过 {seq}", flush=True)
            continue
        if dst.is_file():
            continue
        process_clip(src, dst)
        filled += 1
    print(f"双手补齐新写 {filled} 条，目录 {filled_dir}", flush=True)
    return filled_dir


def _load_train_text() -> dict[str, str]:
    with gzip.open(TRAIN_LABELS, "rb") as handle:
        data = pickle.load(handle)
    texts = {}
    for sample in data.values():
        name = str(sample.get("name") or "")
        texts[name] = str(sample.get("text") or "")
    return texts


def _content_words(text: str) -> list[str]:
    words = []
    for raw in text.lower().split():
        word = raw.strip(".,!?;:\"'«»()[]")
        if len(word) < 2 or word in STOPWORDS:
            continue
        words.append(word)
    return words


def run_bias(split: str, limit: int) -> Path:
    filled_dir = KP_ROOT / split / "twoHands_videos"
    if not filled_dir.is_dir():
        raise SystemExit(f"还没有补齐后的关键点: {filled_dir}")
    names = sorted(p.stem for p in filled_dir.glob("*.npz"))
    if limit > 0:
        names = names[:limit]
    if not names:
        raise SystemExit(f"{filled_dir} 里没有 npz")

    os.environ["PHOENIX_VIDEO_DIR"] = str(filled_dir)
    os.environ["SLOT5_OUT"] = str(BIAS_ROOT / "slot5_cache" / split)
    sys.path.insert(0, str(SLOT5))
    # slot5 在较新的 PyTorch 里写了 weights_only，这里的 1.11 不认识这个参数。
    import torch
    _torch_load = torch.load

    def _load(*args, **kwargs):
        kwargs.pop("weights_only", None)
        return _torch_load(*args, **kwargs)

    torch.load = _load

    from step3_train_5way import JointTriplet, encode_all_streams, ensure_cache, load_pool

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(STREAM_CKPT, map_location="cpu")
    pool = load_pool(device)
    model = JointTriplet(pool).to(device)
    model.load_state_dict(bundle["state"], strict=True)
    model.eval()
    packs = ensure_cache(names, quiet=False)
    _, queries = encode_all_streams(model, packs, device)

    bank = np.load(STREAM_NPZ, allow_pickle=True)
    library_names = [str(name) for name in bank["gfslt_name"].tolist()]
    library = np.asarray(bank["z_stream"], np.float32)
    keep = np.linalg.norm(library, axis=1) > 1e-6
    library = library[keep]
    library_names = [name for name, ok in zip(library_names, keep) if ok]
    library = library / np.clip(np.linalg.norm(library, axis=1, keepdims=True), 1e-6, None)

    texts = _load_train_text()
    table = {}
    used = 0
    for stem, vector in zip(names, queries):
        full_name = f"{split}/{stem}"
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            table[full_name] = {"words": [], "neighbors": []}
            continue
        query = vector / norm
        order = np.argsort(-(library @ query))[:NEIGHBORS]
        picked = [library_names[int(i)] for i in order]
        counts = Counter()
        for neighbor in picked:
            counts.update(_content_words(texts.get(neighbor, "")))
        words = [word for word, count in counts.most_common() if count >= MIN_COUNT]
        table[full_name] = {"words": words, "neighbors": picked}
        used += 1
    BIAS_ROOT.mkdir(parents=True, exist_ok=True)
    dest = BIAS_ROOT / f"{split}.json"
    dest.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"近邻词表 {dest} 句子={len(table)} 编出来={used}", flush=True)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--stage", choices=["all", "keypoints", "bias"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条，0 表示全部")
    parser.add_argument("--seqs", default="", help="只处理这些句子名，用逗号分开。验证时按当前这一批传入。")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seqs = [item for item in args.seqs.split(",") if item] or None

    if args.stage == "keypoints":
        run_keypoints(args.split, args.limit, args.workers, seqs=seqs)
        return
    if args.stage == "bias":
        run_bias(args.split, args.limit)
        return

    try:
        import mediapipe  # noqa: F401
        run_keypoints(args.split, args.limit, args.workers, seqs=seqs)
    except ImportError:
        if not MEDIAPIPE_PYTHON.is_file():
            raise SystemExit(f"找不到 MediaPipe 的 Python: {MEDIAPIPE_PYTHON}")
        cmd = [
            str(MEDIAPIPE_PYTHON),
            str(Path(__file__).resolve()),
            "--stage", "keypoints",
            "--split", args.split,
            "--limit", str(args.limit),
            "--seqs", args.seqs,
            "--workers", str(args.workers),
        ]
        print("当前环境没有 MediaPipe，改用", MEDIAPIPE_PYTHON, flush=True)
        subprocess.check_call(cmd)
    run_bias(args.split, args.limit)


if __name__ == "__main__":
    main()
