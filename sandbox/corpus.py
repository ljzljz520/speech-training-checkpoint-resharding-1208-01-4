"""Long/short sentence corpus construction.

Each sentence is a display string plus a vowel pattern.  Pattern tokens:
  ``a o e i u``  unstressed syllable carrying that vowel
  ``A O E I U``  the practiced target vowel: long, loud, stressed
  ``_``          neutral schwa-like context syllable
Every sentence has exactly one uppercase target.  Four seeded acoustic
variants per sentence make the recording set; an extra held-out eval set
feeds the listening/prediction panel.
"""

from __future__ import annotations

import json
import os
from array import array
from dataclasses import dataclass

from . import config as C
from .audio import Lcg, render_sentence, write_wav
from .features import extract_features

# (display text, target vowel, pattern)
SHORT_SENTENCES: list[tuple[str, str, str]] = [
    ("妈妈骑马", "a", "a A i a"),
    ("爸爸打靶", "a", "a _ a A"),
    ("妈妈爱马", "a", "a a A a"),
    ("打靶阿爸", "a", "a A _ a"),
    ("波波摸螺", "o", "o A o _"),
    ("婆婆卧波", "o", "o _ _ O"),
    ("馍馍多咯", "o", "o o O _"),
    ("坡上卧佛", "o", "O _ o o"),
    ("哥哥喝水", "e", "e E _ i"),
    ("热河客车", "e", "_ e _ E"),
    ("天鹅唱歌", "e", "_ E _ e"),
    ("舍得喝彩", "e", "e _ E _"),
    ("衣衣啼鸡", "i", "i I i _"),
    ("弟弟洗衣", "i", "i _ _ I"),
    ("米粒滴溪", "i", "i _ I i"),
    ("机器提米", "i", "_ i I _"),
    ("乌屋书鼓", "u", "u U _ u"),
    ("姑姑徒步", "u", "u _ _ U"),
    ("小鹿露珠", "u", "_ u _ U"),
    ("蜘蛛吐丝", "u", "_ _ U i"),
]

LONG_SENTENCES: list[tuple[str, str, str]] = [
    ("妈妈带着爸爸去公园看大马", "a", "a a _ _ a a _ _ _ a A"),
    ("河边的阿婆每天早上都来打靶", "a", "_ _ _ a _ _ _ _ _ a A _"),
    ("暑假里爸爸带我和妈妈去骑马", "a", "_ _ _ a _ a _ _ _ a A"),
    ("广场上阿姨大声唱着好听的歌", "a", "_ _ a _ a _ _ _ _ A _ _"),
    ("波波和婆婆一起在坡上摸海螺", "o", "o O _ o _ _ _ O _ o _"),
    ("圆圆的月亮照在静静的小河边", "o", "_ O _ _ _ _ _ _ _ _ o _"),
    ("哥哥把热乎乎的馍馍分给大家", "o", "e _ _ _ _ o O _ _ _ _"),
    ("坡上的卧佛看着波浪来来去去", "o", "O _ _ o _ _ o _ _ _ o"),
    ("哥哥每天喝水之后才去河边唱歌", "e", "e _ _ e _ _ _ _ _ e E _"),
    ("热河边上的客车慢慢开过小桥", "e", "_ e _ _ _ E _ _ _ _ _"),
    ("白天鹅在清清的河面上快乐唱歌", "e", "_ _ E _ _ _ e _ _ _ e _"),
    ("舍得付出的人总能听到喝彩声", "e", "e _ _ _ _ _ _ _ E _ _"),
    ("弟弟穿着新衣坐在溪边洗米粒", "i", "i _ _ I _ _ _ i _ I _"),
    ("机器滴滴答答地把米粒装进袋子", "i", "_ i _ _ _ _ i _ I _ _"),
    ("清晨的树林里小鸡叽叽地啼叫", "i", "_ _ _ _ i _ _ i I _ _"),
    ("姐姐提着篮子去集市买新米", "i", "_ _ _ _ _ _ _ i I _"),
    ("姑姑家的小鹿喜欢喝树叶上的露珠", "u", "u _ _ _ u _ _ _ _ u U"),
    ("小乌龟背着重重的书慢慢爬到屋里", "u", "_ _ _ _ u _ _ _ _ _ u _ U"),
    ("夏日的午后蜘蛛在墙角静静吐丝", "u", "_ _ _ _ _ _ _ _ u U _"),
    ("叔叔带着故事书去公园给孩子读书", "u", "u _ _ _ u _ _ _ _ _ u U"),
]

EVAL_SENTENCES: list[tuple[str, str, str]] = [
    ("马儿在草地上奔跑", "a", "a _ _ _ a A"),
    ("阿婆笑着招手", "a", "A _ _ _ _"),
    ("波浪轻轻摇晃", "o", "o _ _ _ O _"),
    ("佛爷坐在坡上", "o", "O _ _ _ o _"),
    ("河水清澈见底", "e", "e _ _ _ E _"),
    ("天鹅飞过湖面", "e", "_ E _ _ _ _"),
    ("小鸡啄米", "i", "i _ _ I"),
    ("溪水滴滴", "i", "_ i _ i"),
    ("乌鸦回屋", "u", "u _ _ U"),
    ("露珠滚动", "u", "_ _ _ U"),
]


@dataclass
class Recording:
    rid: str
    split: str          # train_short | train_long | eval
    text: str
    target: str
    sentence_index: int
    variant: int
    seed: int
    wav: str
    duration: float


def parse_pattern(pattern: str, rng: Lcg) -> list[tuple[str | None, float, float]]:
    events: list[tuple[str | None, float, float]] = []
    for tok in pattern.split():
        if tok == "_":
            events.append((None, rng.uniform(0.12, 0.20), rng.uniform(0.15, 0.35)))
        elif tok.isupper():
            v = tok.lower()
            events.append((v, rng.uniform(0.46, 0.66), 1.0))
        else:
            events.append((tok, rng.uniform(0.13, 0.23), rng.uniform(0.15, 0.42)))
    return events


def balanced_order(prefix: str) -> list[str]:
    """Deterministic interleaving so every CHUNK-sized slice mixes vowels.

    Sentence tables are grouped four sentences per vowel; recordings are
    four variants per sentence.  Order by (variant, within-vowel sentence
    cycle, vowel) yields sequences like a,o,e,i,u,a,o,e,... so an 8-item
    chunk already contains all five classes.
    """
    order: list[str] = []
    sentences_per_vowel = 4
    for vi in range(C.VARIANTS_PER_SENTENCE):
        for cycle in range(sentences_per_vowel):
            for vk in range(len(C.VOWELS)):
                si = vk * sentences_per_vowel + cycle
                order.append(f"{prefix}_s{si:02d}_v{vi}")
    assert len(order) == len(C.VOWELS) * sentences_per_vowel * C.VARIANTS_PER_SENTENCE
    return order


def _seed_for(kind_code: int, si: int, vi: int) -> int:
    return (C.SEED ^ (kind_code * 1_000_003) ^ (si * 97_431) ^ (vi * 7_919)) & 0xFFFFFFFF


def build_corpus(force: bool = False) -> dict:
    os.makedirs(C.WAV_DIR, exist_ok=True)
    manifest_path = os.path.join(C.DATA_DIR, "manifest.json")
    feat_path = os.path.join(C.DATA_DIR, "features.f64")
    if not force and os.path.exists(manifest_path) and os.path.exists(feat_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    recordings: list[Recording] = []
    jobs: list[tuple[str, str, str, int, int, int]] = []
    for si, (text, vowel, pat) in enumerate(SHORT_SENTENCES):
        for vi in range(C.VARIANTS_PER_SENTENCE):
            rid = f"short_s{si:02d}_v{vi}"
            seed = _seed_for(1, si, vi)
            jobs.append((rid, "train_short", text, vowel, pat, seed))
    for si, (text, vowel, pat) in enumerate(LONG_SENTENCES):
        for vi in range(C.VARIANTS_PER_SENTENCE):
            rid = f"long_s{si:02d}_v{vi}"
            seed = _seed_for(2, si, vi)
            jobs.append((rid, "train_long", text, vowel, pat, seed))
    for ei, (text, vowel, pat) in enumerate(EVAL_SENTENCES):
        for vi in range(2):
            rid = f"eval_e{ei:02d}_v{vi}"
            seed = _seed_for(3, ei, vi)
            jobs.append((rid, "eval", text, vowel, pat, seed))

    feat_blob = array("d")
    raw_train_feats: list[list[float]] = []
    for rid, split, text, vowel, pat, seed in jobs:
        timing_rng = Lcg(seed ^ 0x9E3779B9)
        events = parse_pattern(pat, timing_rng)
        samples = render_sentence(events, seed)
        wav_rel = os.path.join("wav", rid + ".wav")
        write_wav(os.path.join(C.DATA_DIR, wav_rel), samples)
        feats = extract_features(samples)
        if len(feats) != C.FEATURE_DIM:
            raise RuntimeError(f"{rid}: bad feature dim {len(feats)}")
        feat_blob.extend(feats)
        if split.startswith("train"):
            raw_train_feats.append(feats)
        recordings.append(Recording(
            rid=rid, split=split, text=text, target=vowel,
            sentence_index=-1, variant=-1, seed=seed,
            wav=wav_rel, duration=len(samples) / C.SAMPLE_RATE,
        ))

    n_train = len(raw_train_feats)
    mean = [0.0] * C.FEATURE_DIM
    std = [0.0] * C.FEATURE_DIM
    for f in raw_train_feats:
        for i in range(C.FEATURE_DIM):
            mean[i] += f[i]
    mean = [m / n_train for m in mean]
    for f in raw_train_feats:
        for i in range(C.FEATURE_DIM):
            d = f[i] - mean[i]
            std[i] += d * d
    std = [math_sqrt(s / n_train) for s in std]
    std = [s if s > 1e-6 else 1.0 for s in std]

    with open(feat_path, "wb") as f:
        f.write(feat_blob.tobytes())

    manifest = {
        "schema": "pronunciation-sandbox-corpus/1",
        "seed": C.SEED,
        "sample_rate": C.SAMPLE_RATE,
        "feature_dim": C.FEATURE_DIM,
        "vowels": list(C.VOWELS),
        "feature_mean": mean,
        "feature_std": std,
        "train_order": {
            "train_short": balanced_order("short"),
            "train_long": balanced_order("long"),
        },
        "recordings": [r.__dict__ for r in recordings],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return manifest


def math_sqrt(x: float) -> float:
    import math
    return math.sqrt(max(0.0, x))


class Corpus:
    def __init__(self, manifest: dict, features: list[list[float]]):
        self.manifest = manifest
        self.features = features
        self.by_id: dict[str, tuple[int, dict]] = {
            r["rid"]: (i, r) for i, r in enumerate(manifest["recordings"])
        }
        self.mean = manifest["feature_mean"]
        self.std = manifest["feature_std"]
        self.vowels = manifest["vowels"]
        self.train_order = manifest.get("train_order", {})

    @classmethod
    def load(cls) -> "Corpus":
        manifest_path = os.path.join(C.DATA_DIR, "manifest.json")
        feat_path = os.path.join(C.DATA_DIR, "features.f64")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        with open(feat_path, "rb") as f:
            blob = f.read()
        arr = array("d")
        arr.frombytes(blob)
        dim = manifest["feature_dim"]
        features = [list(arr[i * dim:(i + 1) * dim])
                    for i in range(len(manifest["recordings"]))]
        return cls(manifest, features)

    def rows(self, split: str) -> list[tuple[str, list[float], int]]:
        """Return (recording_id, raw features, label_index) in training order."""
        ordered_ids = self.train_order.get(split)
        if ordered_ids is None:
            ordered_ids = [r["rid"] for r in self.manifest["recordings"] if r["split"] == split]
        out = []
        for rid in ordered_ids:
            idx, rec = self.by_id[rid]
            out.append((rid, self.features[idx], C.VOWELS.index(rec["target"])))
        return out

    def normalized(self, rid: str) -> list[float]:
        idx, _ = self.by_id[rid]
        f = self.features[idx]
        return [(f[i] - self.mean[i]) / self.std[i] for i in range(C.FEATURE_DIM)]

    def raw(self, rid: str) -> list[float]:
        idx, _ = self.by_id[rid]
        return self.features[idx]

    def recording(self, rid: str) -> dict:
        return self.by_id[rid][1]

    def wav_path(self, rid: str) -> str:
        return os.path.join(C.DATA_DIR, self.recording(rid)["wav"])

    def split_ids(self, split: str) -> list[str]:
        return [r["rid"] for r in self.manifest["recordings"] if r["split"] == split]
