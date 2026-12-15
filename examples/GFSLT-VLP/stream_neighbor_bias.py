"""束搜索时给近邻德文词加一点分。不参加训练。

json 由 tools/prepare_stream_neighbor_bias.py 写成。键是样本名，
例如 dev/11August_2010_Wednesday_tagesschau-2，值里有 words。
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

# 加在对应词片的分数上。束搜索仍可改选别的词。
BIAS_BONUS = 1.0


def load_bias_table(path: str) -> dict:
    folder = Path(path)
    files = [folder] if folder.is_file() else sorted(folder.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"找不到近邻词表: {path}")
    table = {}
    for item in files:
        table.update(json.loads(item.read_text(encoding="utf-8")))
    return table


def phrases_for_batch(names, table, tokenizer):
    """每个句子一组词片编号。一个德语词可能被切成好几片。"""
    batch = []
    for name in names:
        entry = table.get(str(name), {})
        phrases = []
        for word in entry.get("words", []):
            ids = tokenizer.encode(word, add_special_tokens=False)
            if ids:
                phrases.append([int(i) for i in ids])
        batch.append(phrases)
    return batch


def _next_piece(prev: list, phrase: list):
    """前一个词片已经出现时，才给下一个词片加分。单词的第一片随时可以加分。"""
    if not phrase:
        return None
    matched = 0
    longest = min(len(prev), len(phrase) - 1)
    for length in range(longest, 0, -1):
        if prev[-length:] == phrase[:length]:
            matched = length
            break
    if matched >= len(phrase):
        return None
    return phrase[matched]


class NeighborWordBias(LogitsProcessor):
    def __init__(self, phrases, num_beams: int, bonus: float = BIAS_BONUS):
        self.phrases = phrases
        self.num_beams = num_beams
        self.bonus = bonus

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        beams = self.num_beams
        if scores.size(0) != len(self.phrases) * beams:
            raise RuntimeError(
                f"束搜索批大小应为 {len(self.phrases) * beams}，实际是 {scores.size(0)}"
            )
        for sample_i, phrases in enumerate(self.phrases):
            if not phrases:
                continue
            rows = input_ids[sample_i * beams:(sample_i + 1) * beams]
            block = scores[sample_i * beams:(sample_i + 1) * beams]
            for beam_i in range(beams):
                prev = rows[beam_i].tolist()
                for phrase in phrases:
                    nxt = _next_piece(prev, phrase)
                    if nxt is not None:
                        block[beam_i, nxt] += self.bonus
        return scores


def filter_words_in_text(names, table, references):
    """只留下这条标准译文里真正出现过的近邻词。用来检查词槽名单是否选错。"""
    filtered = {}
    for name, reference in zip(names, references):
        entry = dict(table.get(str(name), {}))
        allowed = set(str(reference).lower().split())
        entry["words"] = [word for word in entry.get("words", []) if word in allowed]
        filtered[str(name)] = entry
    return filtered


def build_processor(names, table, tokenizer, num_beams: int, bonus: float = BIAS_BONUS) -> LogitsProcessorList:
    phrases = phrases_for_batch(names, table, tokenizer)
    return LogitsProcessorList([NeighborWordBias(phrases, num_beams=num_beams, bonus=bonus)])


# 流向量只能稳定看出整句的天气和方向。温度、地名、数字不参与确认。
WEATHER_CLASSES = {
    "regen": ("REGEN", "SCHAUER", "NIESEL", "TROPFEN"),
    "schnee": ("SCHNEE", "FLOCKEN", "GRAUPEL"),
    "sonne": ("SONNE", "FREUNDLICH", "KLAR"),
    "wolke": ("WOLKE", "BEWOELKT", "BEDECKT"),
    "gewitter": ("GEWITTER", "BLITZ", "DONNER", "UNWETTER", "HAGEL"),
    "wind": ("WIND", "WEHEN", "STURM", "BOEE", "ORKAN", "FOEHN"),
    "nebel": ("NEBEL", "DUNST"),
}
DIRECTION_CLASSES = {"NORD", "SUED", "WEST", "OST", "NORDWEST", "SUEDOST", "SUEDWEST", "NORDOST"}
CLASS_VOTES = 5


def _fold_word(word: str) -> str:
    word = word.lower().strip(".,;:!?\"“”„()[]»«")
    return word.translate(str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}))


def _class_lexicon(extra: bool = False):
    """折叠后的德文词 -> 类别。extra 时再加上时间和程度，这两格也按具体 gloss 表决。"""
    cache = getattr(_class_lexicon, "extra" if extra else "base", None)
    if cache is not None:
        return cache
    lexicon_path = Path("/data2/wsun/slot5_stream_20261126/data/translation_slot_lexicon.json")
    payload = json.loads(lexicon_path.read_text(encoding="utf-8"))
    mapping = {}
    for word, info in payload["word_to_slot"].items():
        gloss = info.get("gloss") or ""
        parts = set(gloss.split("+"))
        classes = set()
        if info.get("slot") == "weather":
            for name, keys in WEATHER_CLASSES.items():
                if parts & set(keys):
                    classes.add("weather:" + name)
        elif info.get("slot") == "direction" and gloss in DIRECTION_CLASSES:
            classes.add("direction:" + gloss)
        elif extra and info.get("slot") in ("time", "degree") and gloss:
            classes.add(info["slot"] + ":" + gloss)
        if classes:
            mapping[word] = classes
    if extra:
        _class_lexicon.extra = mapping
    else:
        _class_lexicon.base = mapping
    return mapping


def _classes_in_text(text: str, extra: bool = False) -> set:
    found = set()
    mapping = _class_lexicon(extra)
    for raw in str(text).split():
        found |= mapping.get(_fold_word(raw), set())
    return found


def _train_texts():
    if getattr(_train_texts, "cache", None) is not None:
        return _train_texts.cache
    import sys
    tool_dir = str(Path(__file__).resolve().parent / "tools")
    if tool_dir not in sys.path:
        sys.path.insert(0, tool_dir)
    from prepare_stream_neighbor_bias import _load_train_text
    _train_texts.cache = _load_train_text()
    return _train_texts.cache


def class_words_for_neighbors(neighbor_names, extra: bool = False) -> list:
    """8 条近邻里，某一类至少出现在 5 条中，才留下这类里近邻真正写过的词。"""
    texts = _train_texts()
    neighbor_texts = [texts.get(name, "") for name in neighbor_names]
    counts = {}
    for text in neighbor_texts:
        for name in _classes_in_text(text, extra):
            counts[name] = counts.get(name, 0) + 1
    accepted = {name for name, count in counts.items() if count >= CLASS_VOTES}
    if not accepted:
        return []
    mapping = _class_lexicon(extra)
    kept = []
    seen = set()
    for text in neighbor_texts:
        for raw in str(text).split():
            word = raw.strip(".,;:!?\"“”„()[]»«").lower()
            if not word or word in seen:
                continue
            if mapping.get(_fold_word(word), set()) & accepted:
                seen.add(word)
                kept.append(word)
    return kept


class ClassConfirmBias(LogitsProcessor):
    """只确认模型已经排进前若干名的类内词，不把近邻词塞进句子。"""

    def __init__(self, phrases, num_beams: int, bonus: float = 0.2, topk: int = 5):
        self.phrases = phrases
        self.num_beams = num_beams
        self.bonus = bonus
        self.topk = topk

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        beams = self.num_beams
        if scores.size(0) != len(self.phrases) * beams:
            raise RuntimeError(
                f"束搜索批大小应为 {len(self.phrases) * beams}，实际是 {scores.size(0)}"
            )
        for sample_i, phrases in enumerate(self.phrases):
            if not phrases:
                continue
            rows = input_ids[sample_i * beams:(sample_i + 1) * beams]
            block = scores[sample_i * beams:(sample_i + 1) * beams]
            for beam_i in range(beams):
                prev = rows[beam_i].tolist()
                ranked = set(torch.topk(block[beam_i], k=min(self.topk, block.size(1))).indices.tolist())
                for phrase in phrases:
                    nxt = _next_piece(prev, phrase)
                    if nxt is not None and nxt in ranked:
                        block[beam_i, nxt] += self.bonus
        return scores


def build_class_processor(names, table, tokenizer, num_beams: int, bonus: float = 0.2, topk: int = 5, extra: bool = False) -> LogitsProcessorList:
    phrases = []
    for name in names:
        words = class_words_for_neighbors(table.get(str(name), {}).get("neighbors", []), extra=extra)
        one = []
        for word in words:
            ids = tokenizer.encode(word, add_special_tokens=False)
            if ids:
                one.append([int(i) for i in ids])
        phrases.append(one)
    return LogitsProcessorList([ClassConfirmBias(phrases, num_beams=num_beams, bonus=bonus, topk=topk)])


class OnlineNeighborBias:
    """验证走到哪一批，就只算这一批。流编码器只在第一次用到时加载。"""

    def __init__(self):
        self.table = {}
        self._model = None
        self._library = None
        self._library_names = None
        self._texts = None

    def ensure(self, names):
        return _ensure_online(self, names)


def _ensure_online(session: "OnlineNeighborBias", names):
    import subprocess
    import sys
    from pathlib import Path

    prepare_path = Path(__file__).resolve().parent / "tools" / "prepare_stream_neighbor_bias.py"
    tool_dir = str(prepare_path.parent)
    if tool_dir not in sys.path:
        sys.path.insert(0, tool_dir)
    import prepare_stream_neighbor_bias as prep

    import json
    pending = {}
    for name in names:
        full = str(name)
        if full in session.table:
            continue
        if "/" not in full:
            session.table[full] = {"words": [], "neighbors": []}
            continue
        split, stem = full.split("/", 1)
        # 这条视频以前验证时已经算过，就直接读那一条的结果，不再重算。
        cache = prep.BIAS_ROOT / "seen" / split / f"{stem}.json"
        if cache.is_file():
            session.table[full] = json.loads(cache.read_text(encoding="utf-8"))
            continue
        pending.setdefault(split, []).append(stem)

    for split, stems in pending.items():
        need_kp = [
            stem for stem in stems
            if not (prep.KP_ROOT / split / "twoHands_videos" / f"{stem}.npz").is_file()
        ]
        if need_kp:
            print(f"这一批补关键点 {split}: {need_kp}", flush=True)
            subprocess.check_call([
                str(prep.MEDIAPIPE_PYTHON),
                str(prepare_path),
                "--stage", "keypoints",
                "--split", split,
                "--seqs", ",".join(need_kp),
                "--workers", "1",
            ])
        _encode_stems(session, prep, split, stems)
    return session.table


def _encode_stems(session, prep, split, stems):
    import json
    import os

    _load_retriever(session, prep)
    filled = prep.KP_ROOT / split / "twoHands_videos"
    os.environ["PHOENIX_VIDEO_DIR"] = str(filled)
    import train_frame_token_pool as frames
    frames.VIDEO_DIR = filled

    packs = []
    good = []
    for stem in stems:
        full = f"{split}/{stem}"
        if full in session.table:
            continue
        pack = frames.cache_video(stem)
        if pack is None or len(pack) < 4:
            session.table[full] = {"words": [], "neighbors": []}
            print(f"{full} 关键点不足，这一条不加分", flush=True)
            continue
        packs.append(pack)
        good.append(stem)
    if not packs:
        return
    import torch
    with torch.no_grad():
        _, vectors = session._model.encode_stream(packs)
    vectors = vectors.cpu().numpy()
    for stem, vector in zip(good, vectors):
        full = f"{split}/{stem}"
        session.table[full] = _retrieve(session, prep, vector)
        cache = prep.BIAS_ROOT / "seen" / split
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{stem}.json").write_text(
            json.dumps(session.table[full], ensure_ascii=False), encoding="utf-8"
        )
        print(f"{full} 近邻词: {session.table[full]['words']}", flush=True)


def _load_retriever(session, prep):
    if session._model is not None:
        return
    import sys
    import torch

    slot5 = str(prep.SLOT5)
    if slot5 not in sys.path:
        sys.path.insert(0, slot5)
    _torch_load = torch.load

    def _load(*args, **kwargs):
        kwargs.pop("weights_only", None)
        return _torch_load(*args, **kwargs)

    torch.load = _load
    from step3_train_5way import JointTriplet, load_pool

    # 放在 CPU 上，避免和正在验证的 RGB 模型抢显存。
    device = torch.device("cpu")
    bundle = torch.load(prep.STREAM_CKPT, map_location="cpu")
    pool = load_pool(device)
    model = JointTriplet(pool).to(device)
    model.load_state_dict(bundle["state"], strict=True)
    model.eval()
    session._model = model

    bank = np_load_bank(prep)
    session._library_names = bank[0]
    session._library = bank[1]
    session._texts = prep._load_train_text()
    print(f"流向量检索库已载入: {len(session._library_names)} 条训练句", flush=True)


def np_load_bank(prep):
    import numpy as np
    bank = np.load(prep.STREAM_NPZ, allow_pickle=True)
    names = [str(name) for name in bank["gfslt_name"].tolist()]
    library = np.asarray(bank["z_stream"], np.float32)
    keep = np.linalg.norm(library, axis=1) > 1e-6
    library = library[keep]
    names = [name for name, ok in zip(names, keep) if ok]
    library = library / np.clip(np.linalg.norm(library, axis=1, keepdims=True), 1e-6, None)
    return names, library


def _retrieve(session, prep, vector):
    import numpy as np
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        return {"words": [], "neighbors": []}
    query = vector / norm
    order = np.argsort(-(session._library @ query))[:prep.NEIGHBORS]
    picked = [session._library_names[int(i)] for i in order]
    from collections import Counter
    counts = Counter()
    for neighbor in picked:
        counts.update(prep._content_words(session._texts.get(neighbor, "")))
    words = [word for word, count in counts.most_common() if count >= prep.MIN_COUNT]
    return {"words": words, "neighbors": picked}
