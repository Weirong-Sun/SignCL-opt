"""微调时使用的译文流向量。

向量来自冻结的译文流编码器，训练中不再更新。
训练集直接读 gfslt_stream_vectors_translation.npz。
验证集和测试集用同一套权重编一次，写到缓存，避免每轮重新编。
"""
from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

SLOT5 = Path("/data2/wsun/slot5_stream_20261126")
TRANSLATION_NPZ = SLOT5 / "out" / "gfslt_stream_vectors_translation.npz"
TRANSLATION_CKPT = SLOT5 / "out" / "triplet_frame_stream_slot_knn_translation_last.pt"
TRANSLATION_KNN = SLOT5 / "out" / "slot_knn" / "sentence_slot_knn_translation.npz"
KP_ROOT = Path("/data2/wsun/datasets/mediaPipe_phoenix_eval")
DEVTEST_CACHE = Path(__file__).resolve().parent / "out" / "translation_stream_devtest.npz"

# 和 slot5 的 5 路对比一样：1 个正样本，8 个负样本，间隔 0.3。
N_NEG = 8
MARGIN = 0.3


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, np.float32)
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    keep = norm[:, 0] > 1e-6
    vectors = vectors.copy()
    vectors[keep] = vectors[keep] / np.clip(norm[keep], 1e-6, None)
    vectors[~keep] = 0.0
    return vectors


def _read_npz(path: Path):
    bank = np.load(path, allow_pickle=True)
    names = [str(name) for name in bank["gfslt_name"].tolist()]
    vectors = _normalize(bank["z_stream"])
    return names, vectors


def ensure_devtest_cache() -> None:
    """用冻结的译文权重，把已有关键点的验证集和测试集编成 128 维。"""
    if DEVTEST_CACHE.is_file():
        return
    DEVTEST_CACHE.parent.mkdir(parents=True, exist_ok=True)
    lock_path = DEVTEST_CACHE.with_suffix(".lock")
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if DEVTEST_CACHE.is_file():
            return
        names = []
        vectors = []
        for split in ("dev", "test"):
            part = DEVTEST_CACHE.parent / f"translation_stream_{split}.npz"
            if not part.is_file():
                # 每个划分单独开一个进程，避免视频目录在第一次导入后被固定住。
                subprocess.check_call([sys.executable, str(Path(__file__).resolve()), split])
            bank = np.load(part, allow_pickle=True)
            names.extend(str(name) for name in bank["gfslt_name"].tolist())
            vectors.append(np.asarray(bank["z_stream"], np.float32))
        np.savez_compressed(
            DEVTEST_CACHE,
            gfslt_name=np.asarray(names, dtype=object),
            z_stream=np.concatenate(vectors, axis=0),
        )
        print(f"验证集和测试集的译文流向量已写入 {DEVTEST_CACHE}，共 {len(names)} 条", flush=True)


def _encode_split(split: str):
    video_dir = KP_ROOT / split / "twoHands_videos"
    stems = sorted(p.stem for p in video_dir.glob("*.npz"))
    if not stems:
        raise FileNotFoundError(f"没有关键点: {video_dir}")
    os.environ["PHOENIX_VIDEO_DIR"] = str(video_dir)
    os.environ["SLOT5_OUT"] = str(DEVTEST_CACHE.parent / f"slot5_cache_{split}")

    import sys
    if str(SLOT5) not in sys.path:
        sys.path.insert(0, str(SLOT5))
    _torch_load = torch.load

    def _load(*args, **kwargs):
        kwargs.pop("weights_only", None)
        return _torch_load(*args, **kwargs)

    torch.load = _load
    from step3_train_5way import JointTriplet, ensure_cache, load_pool

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(TRANSLATION_CKPT, map_location="cpu")
    pool = load_pool(device)
    model = JointTriplet(pool).to(device)
    model.load_state_dict(bundle["state"], strict=True)
    model.eval()
    packs = ensure_cache(stems, quiet=False)
    valid = [i for i, pack in enumerate(packs) if pack is not None and len(pack) >= 4]
    vecs = np.zeros((len(stems), 128), np.float32)
    with torch.no_grad():
        for start in range(0, len(valid), 8):
            chosen = valid[start:start + 8]
            _, zs = model.encode_stream([packs[i] for i in chosen])
            vecs[chosen] = zs.detach().cpu().numpy()
            print(f"{split} 流向量 {min(start + 8, len(valid))}/{len(valid)}", flush=True)
    del model, pool
    if device.type == "cuda":
        torch.cuda.empty_cache()
    full_names = [f"{split}/{stem}" for stem in stems]
    return full_names, _normalize(vecs)


if __name__ == "__main__":
    split_name = sys.argv[1]
    encoded_names, encoded_vectors = _encode_split(split_name)
    destination = DEVTEST_CACHE.parent / f"translation_stream_{split_name}.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        gfslt_name=np.asarray(encoded_names, dtype=object),
        z_stream=encoded_vectors,
    )
    print(f"写入 {destination}，{len(encoded_names)} 条", flush=True)


def load_stream_bank():
    """返回向量表、名字下标、每条训练句的译文词槽近邻下标。"""
    train_names, train_vectors = _read_npz(TRANSLATION_NPZ)
    if not DEVTEST_CACHE.is_file():
        raise FileNotFoundError(f"还没有验证/测试流向量缓存: {DEVTEST_CACHE}")
    extra_names, extra_vectors = _read_npz(DEVTEST_CACHE)
    names = train_names + extra_names
    vectors = np.concatenate([train_vectors, extra_vectors], axis=0)
    name_to_row = {}
    for row, name in enumerate(names):
        if name:
            name_to_row[name] = row
            name_to_row.setdefault(name.split("/")[-1], row)

    knn = np.load(TRANSLATION_KNN, allow_pickle=True)
    knn_names = [str(name) for name in knn["names"].tolist()]
    knn_idx = np.asarray(knn["knn_idx"])
    neighbors = {}
    for row, stem in enumerate(knn_names):
        full = f"train/{stem}"
        if full not in name_to_row and stem not in name_to_row:
            continue
        anchor = name_to_row.get(full, name_to_row.get(stem))
        picked = []
        for other in knn_idx[row]:
            other = int(other)
            if other < 0 or other >= len(knn_names):
                continue
            other_stem = knn_names[other]
            other_full = f"train/{other_stem}"
            other_row = name_to_row.get(other_full, name_to_row.get(other_stem))
            if other_row is None or other_row == anchor:
                continue
            picked.append(other_row)
        if picked:
            neighbors[full] = picked
            neighbors[stem] = picked
    train_rows = [name_to_row[name] for name in train_names if name]
    print(
        f"译文流向量 {len(names)} 条，其中训练近邻 {len(set(neighbors))} 个名字",
        flush=True,
    )
    return {
        "vectors": torch.from_numpy(vectors),
        "name_to_row": name_to_row,
        "neighbors": neighbors,
        "train_rows": train_rows,
    }
