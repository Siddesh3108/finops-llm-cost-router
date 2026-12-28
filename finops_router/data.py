"""Banking77 loading and synthetic-but-reproducible traffic generation.

Banking77 (PolyAI, CC BY 4.0) is bundled under ``data/banking77`` so the project
works offline. If the files are missing they are downloaded from GitHub.
"""
from __future__ import annotations

import csv
import os
import random
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import PROJECT_ROOT

BANKING77_URLS = {
    "train": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    "test": "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}


class DataError(RuntimeError):
    """Raised when the dataset cannot be found or parsed."""


@dataclass
class Banking77:
    train_texts: List[str]
    train_labels: List[str]
    test_texts: List[str]
    test_labels: List[str]
    labels: List[str]

    def subset(self, max_train: Optional[int] = None, max_test: Optional[int] = None, seed: int = 0) -> "Banking77":
        """Class-balanced subset (keeps every intent present). Used by fast tests."""
        def pick(texts: List[str], labels: List[str], limit: Optional[int]) -> Tuple[List[str], List[str]]:
            if limit is None or limit >= len(texts):
                return list(texts), list(labels)
            rng = random.Random(seed)
            by: Dict[str, List[int]] = {}
            for i, lab in enumerate(labels):
                by.setdefault(lab, []).append(i)
            per = max(1, limit // len(by))
            chosen: List[int] = []
            for lab in sorted(by):
                idx = by[lab][:]
                rng.shuffle(idx)
                chosen.extend(idx[:per])
            chosen.sort()
            return [texts[i] for i in chosen], [labels[i] for i in chosen]

        tr_x, tr_y = pick(self.train_texts, self.train_labels, max_train)
        te_x, te_y = pick(self.test_texts, self.test_labels, max_test)
        return Banking77(tr_x, tr_y, te_x, te_y, list(self.labels))


def _read_csv(path: Path) -> Tuple[List[str], List[str]]:
    texts: List[str] = []
    labels: List[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "text" not in reader.fieldnames or "category" not in reader.fieldnames:
            raise DataError(f"{path}: expected CSV columns 'text' and 'category', got {reader.fieldnames}")
        for row in reader:
            text = " ".join((row.get("text") or "").split())
            label = (row.get("category") or "").strip()
            if text and label:
                texts.append(text)
                labels.append(label)
    if not texts:
        raise DataError(f"{path}: no rows found")
    return texts, labels


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as resp:  # nosec - fixed https URLs
        payload = resp.read()
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_banking77(data_dir: Optional[str] = None, allow_download: bool = True) -> Banking77:
    base = Path(data_dir) if data_dir else PROJECT_ROOT / "data" / "banking77"
    paths = {split: base / f"{split}.csv" for split in ("train", "test")}
    for split, path in paths.items():
        if path.is_file():
            continue
        if not allow_download:
            raise DataError(f"missing {path} and downloads are disabled")
        try:
            _download(BANKING77_URLS[split], path)
        except Exception as exc:  # network errors vary widely
            raise DataError(
                f"Banking77 file {path} is missing and could not be downloaded ({exc}). "
                f"Download {BANKING77_URLS[split]} manually into {base}."
            ) from exc
    tr_x, tr_y = _read_csv(paths["train"])
    te_x, te_y = _read_csv(paths["test"])
    labels = sorted(set(tr_y) | set(te_y))
    return Banking77(tr_x, tr_y, te_x, te_y, labels)


# ---------------------------------------------------------------------------
# traffic simulation
# ---------------------------------------------------------------------------

@dataclass
class StreamItem:
    query: str
    label: str
    kind: str  # fresh | repeat | variant
    base: str = ""  # the original question a repeat/variant derives from (== query for fresh ones)


# p_repeat: chance that a request re-asks something seen before.
# p_variant: of those repeats, the chance that it is lightly reworded (typo, greeting, ...).
# zipf_s: how skewed intent popularity is for brand-new questions (0 = uniform).
SCENARIOS: Dict[str, Dict[str, float]] = {
    "unique": {"p_repeat": 0.0, "p_variant": 0.0, "zipf_s": 0.0},
    "faq": {"p_repeat": 0.5, "p_variant": 0.5, "zipf_s": 1.0},
    "heavy": {"p_repeat": 0.75, "p_variant": 0.5, "zipf_s": 1.2},
}

_PREFIXES = ["hi, ", "hello, ", "hey, ", "please help: ", "quick question: "]
_SUFFIXES = [" please", " thanks", " thank you", ", thanks"]


def perturb(text: str, rng: random.Random) -> str:
    """Label-preserving rewording: case, greeting, politeness, punctuation or a typo."""
    ops = ["lower", "prefix", "suffix", "typo", "punct"]
    for _ in range(6):
        op = rng.choice(ops)
        out = text
        if op == "lower":
            out = text.lower()
        elif op == "prefix":
            out = rng.choice(_PREFIXES) + text[:1].lower() + text[1:]
        elif op == "suffix":
            out = text.rstrip(" .?!") + rng.choice(_SUFFIXES)
        elif op == "punct":
            out = text.rstrip(" .?!") + rng.choice(["?", ".", "!", ""])
        elif op == "typo":
            words = text.split()
            cands = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
            if cands:
                i = rng.choice(cands)
                w = words[i]
                j = rng.randrange(1, len(w) - 1)
                words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
                out = " ".join(words)
        if out != text and out.strip():
            return out
    return text + ("?" if not text.endswith("?") else " please")


def build_stream(
    texts: Sequence[str],
    labels: Sequence[str],
    n: int,
    scenario: str = "faq",
    seed: int = 42,
    p_repeat: Optional[float] = None,
    p_variant: Optional[float] = None,
    zipf_s: Optional[float] = None,
) -> List[StreamItem]:
    """Create ``n`` requests with ground-truth intents.

    Fresh questions are drawn without replacement (intent popularity ~ Zipf). A
    repeat re-asks a uniformly chosen *earlier request*, which makes frequently
    asked questions more likely to be asked again (rich-get-richer, like real FAQs).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario '{scenario}' (choose from {sorted(SCENARIOS)})")
    if len(texts) != len(labels) or not texts:
        raise ValueError("texts and labels must be non-empty and the same length")
    cfg = dict(SCENARIOS[scenario])
    for key, val in (("p_repeat", p_repeat), ("p_variant", p_variant), ("zipf_s", zipf_s)):
        if val is not None:
            cfg[key] = float(val)

    rng = random.Random(seed)
    by_intent: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        by_intent.setdefault(lab, []).append(i)
    intents = sorted(by_intent)
    rng.shuffle(intents)
    for lab in intents:
        rng.shuffle(by_intent[lab])
    weights = [1.0 / ((k + 1) ** cfg["zipf_s"]) for k in range(len(intents))]

    history: List[Tuple[str, str]] = []
    out: List[StreamItem] = []
    for _ in range(int(n)):
        if history and rng.random() < cfg["p_repeat"]:
            base_q, lab = rng.choice(history)
            if rng.random() < cfg["p_variant"]:
                out.append(StreamItem(perturb(base_q, rng), lab, "variant", base_q))
            else:
                out.append(StreamItem(base_q, lab, "repeat", base_q))
            history.append((base_q, lab))
            continue
        avail = [k for k, lab in enumerate(intents) if by_intent[lab]]
        if avail:
            k = rng.choices(avail, weights=[weights[j] for j in avail])[0]
            lab = intents[k]
            idx = by_intent[lab].pop()
            out.append(StreamItem(texts[idx], lab, "fresh", texts[idx]))
            history.append((texts[idx], lab))
        else:  # every distinct question has been used: fall back to re-asking one
            idx = rng.randrange(len(texts))
            out.append(StreamItem(texts[idx], labels[idx], "repeat", texts[idx]))
            history.append((texts[idx], labels[idx]))
    return out
