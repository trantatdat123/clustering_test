"""Event-hotness-preserving deduplication and boilerplate filtering for social posts.

Filters ultra-short / platform auto-caption boilerplate posts (assigning
``BOILERPLATE_LABEL = -2``) and groups exact-content reposts into unique
representatives with multiplicity weights so clustering avoids redundant compute
and centroid/covariance distortion while preserving exact event volume (hotness).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import re
from typing import Optional

import numpy as np

from .dataset import PostCommentDataset

BOILERPLATE_LABEL: int = -2
NOISE_LABEL: int = -1

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TAG_MENTION_RE = re.compile(r"[#@][\w.-]+", re.UNICODE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_TEMPLATE_RE = re.compile(
    r"^(ngày\s+)?\d{1,2}\s+tháng\s+\d{1,2},?\s+\d{4}$"
    r"|^\d+\s+năm\s+(sau|trước)\b"
    r"|từ\s+kho\s+lưu\s+trữ"
    r"|kỷ\s+niệm\s+xưa",
    re.IGNORECASE | re.UNICODE,
)


def canonicalize_for_dedup(text: Optional[str]) -> str:
    """Produce a canonical normalized string key for exact-repost detection.

    Input:
        text (Optional[str]): Raw or NFC-normalized post content string.

    Output:
        str: Lowercase canonical text with URLs, zero-width chars, and redundant whitespace removed.

    Logic:
        1. Return '' if text is None or empty.
        2. Strip HTTP/HTTPS/www URLs and zero-width characters.
        3. Convert to lowercase and collapse consecutive whitespace into single spaces.
    """
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", str(text))
    cleaned = _URL_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip().lower()


def is_boilerplate_post(
    text: Optional[str],
    *,
    min_meaningful_words: int = 4,
    max_template_words: int = 10,
) -> bool:
    """Detect low-information social-media boilerplate captions, pure dates, or ultra-short posts.

    Input:
        text (Optional[str]): Post content string.
        min_meaningful_words (int): Minimum count of non-digit alphanumeric words after removing
            URLs, hashtags (``#...``), and mentions (``@...``) (default 4).
        max_template_words (int): Maximum whitespace-token length where platform auto-caption
            templates (``kỷ niệm xưa``, ``từ kho lưu trữ``, ``X năm sau/trước``, pure dates)
            trigger boilerplate exclusion (default 10).

    Output:
        bool: True if the post should be excluded as boilerplate (``BOILERPLATE_LABEL = -2``),
        else False.

    Logic:
        1. Strip URLs and zero-width chars; return True if empty.
        2. If total whitespace-separated tokens <= ``max_template_words`` and text matches
           platform auto-memory/archive/date regexes, return True.
        3. Strip ``#hashtag`` and ``@mention`` tokens, extract Unicode word tokens ``\\w+``
           excluding pure digits, and return True iff ``len(meaningful_words) < min_meaningful_words``.
    """
    if not text:
        return True
    cleaned = _ZERO_WIDTH_RE.sub("", str(text))
    no_url = _WHITESPACE_RE.sub(" ", _URL_RE.sub(" ", cleaned)).strip()
    if not no_url:
        return True

    raw_tokens = no_url.split()
    if len(raw_tokens) <= max_template_words and _TEMPLATE_RE.search(no_url):
        return True

    no_tags = _TAG_MENTION_RE.sub(" ", no_url)
    words = [w for w in _WORD_RE.findall(no_tags) if not w.isdigit()]
    return len(words) < min_meaningful_words


@dataclass(slots=True)
class WindowUniqueSlice:
    """Deduplicated view of a chronological post window ``[w_start, w_end)`` with local hotness weights."""

    w_start: int
    w_end: int
    unique_post_indices: np.ndarray
    window_multiplicities: np.ndarray
    rel_to_local_u: np.ndarray


@dataclass
class PostDedupIndex:
    """Compact dataset-wide boilerplate & exact-repost index preserving event hotness."""

    n_posts: int
    n_boilerplate: int
    n_valid: int
    n_unique_valid: int
    n_exact_reposts: int
    post_to_global_unit: np.ndarray
    unit_rep_post_idx: np.ndarray
    unit_global_counts: np.ndarray

    def slice_window(self, w_start: int, w_end: int) -> WindowUniqueSlice:
        """Build the deduplicated representation and multiplicity weights for window ``[w_start, w_end)``.

        Input:
            w_start (int): Inclusive window start post index.
            w_end (int): Exclusive window end post index.

        Output:
            WindowUniqueSlice: Unique post positions in ``[w_start, w_end)``, their in-window counts,
            and relative-to-unique mapping array (``-2`` for boilerplate, ``0 .. U_w - 1`` otherwise).

        Logic:
            1. Slice ``units = post_to_global_unit[w_start:w_end]``.
            2. Scan units chronologically: preserve ``-2`` for boilerplate; on first occurrence of
               unit ``u`` in this window, record its global post index and assign a new local slot
               ``0 .. U_w - 1``; increment ``window_multiplicities[local_slot]`` on every repeat.
        """
        units = self.post_to_global_unit[w_start:w_end]
        n_win = len(units)
        rel_to_local = np.full(n_win, BOILERPLATE_LABEL, dtype=np.int32)
        unit_to_local: dict[int, int] = {}
        unique_indices: list[int] = []
        mults: list[int] = []

        for rel_i, u in enumerate(units.tolist()):
            if u < 0:
                continue
            loc = unit_to_local.get(u)
            if loc is None:
                loc = len(unique_indices)
                unit_to_local[u] = loc
                unique_indices.append(w_start + rel_i)
                mults.append(1)
            else:
                mults[loc] += 1
            rel_to_local[rel_i] = loc

        return WindowUniqueSlice(
            w_start=int(w_start),
            w_end=int(w_end),
            unique_post_indices=np.asarray(unique_indices, dtype=np.int32),
            window_multiplicities=np.asarray(mults, dtype=np.int32),
            rel_to_local_u=rel_to_local,
        )

    def propagate_exact_duplicates(self, labels: np.ndarray) -> np.ndarray:
        """Ensure all exact-content reposts across all windows share one consistent cluster ID.

        Input:
            labels (np.ndarray): 1D integer label array of length ``n_posts`` produced before final map-back.

        Output:
            np.ndarray: Updated int32 array of length ``n_posts`` where boilerplate is ``-2`` and
            every post sharing global unit ``u`` receives the same cluster label.

        Logic:
            1. Determine each global unit ``u``'s canonical label: if any occurrence of ``u`` has a
               non-negative cluster label, pick the most frequent non-negative label (breaking ties
               by earliest occurrence via ``unit_rep_post_idx``); otherwise keep ``NOISE_LABEL`` (-1).
            2. Scatter ``unit_label[post_to_global_unit[i]]`` across all valid posts ``i`` and enforce
               ``BOILERPLATE_LABEL`` (-2) wherever ``post_to_global_unit[i] == -2``.
        """
        arr = np.asarray(labels, dtype=np.int32)
        n = min(len(arr), self.n_posts)
        out = np.full(n, BOILERPLATE_LABEL, dtype=np.int32)
        units = self.post_to_global_unit[:n]

        n_units = self.n_unique_valid
        if n_units == 0 or n == 0:
            return out

        unit_label = np.full(n_units, NOISE_LABEL, dtype=np.int32)
        # Fast path for representative labels
        rep_mask = self.unit_rep_post_idx < n
        rep_units = np.flatnonzero(rep_mask)
        if len(rep_units) > 0:
            rep_lbls = arr[self.unit_rep_post_idx[rep_units]]
            valid_rep = rep_lbls >= 0
            unit_label[rep_units[valid_rep]] = rep_lbls[valid_rep]

        # Resolve units whose multiple occurrences may have non-negative labels across windows
        multi_votes: dict[int, Counter[int]] = {}
        for post_i, (u, lbl) in enumerate(zip(units.tolist(), arr[:n].tolist())):
            if u < 0 or lbl < 0:
                continue
            if self.unit_global_counts[u] > 1:
                cnt = multi_votes.get(u)
                if cnt is None:
                    cnt = Counter()
                    multi_votes[u] = cnt
                cnt[lbl] += 1
            elif unit_label[u] < 0:
                unit_label[u] = lbl

        for u, cnt in multi_votes.items():
            # Prefer majority non-negative cluster; if tied, prefer representative's label if tied at top
            top_items = cnt.most_common()
            best_lbl, best_freq = top_items[0]
            rep_idx = int(self.unit_rep_post_idx[u])
            if rep_idx < n:
                rep_lbl = int(arr[rep_idx])
                if rep_lbl >= 0 and cnt.get(rep_lbl, 0) == best_freq:
                    best_lbl = rep_lbl
            unit_label[u] = int(best_lbl)

        valid_posts = units >= 0
        out[valid_posts] = unit_label[units[valid_posts]]
        return out

    def summary_dict(self) -> dict[str, int | float]:
        """Return JSON-serializable deduplication statistics.

        Input:
            None.

        Output:
            dict[str, int | float]: Counts and percentages of boilerplate, unique valid posts,
            and exact reposts mapped back for event hotness.

        Logic:
            Compute percentages relative to ``max(n_posts, 1)`` and return plain Python scalars.
        """
        denom = max(int(self.n_posts), 1)
        return {
            "n_posts": int(self.n_posts),
            "n_boilerplate": int(self.n_boilerplate),
            "boilerplate_pct": round(self.n_boilerplate / denom * 100.0, 2),
            "n_valid": int(self.n_valid),
            "n_unique_valid": int(self.n_unique_valid),
            "n_exact_reposts": int(self.n_exact_reposts),
            "repost_pct": round(self.n_exact_reposts / denom * 100.0, 2),
        }


def build_post_dedup_index(
    dataset: PostCommentDataset,
    *,
    n_posts: Optional[int] = None,
    min_meaningful_words: int = 4,
    max_template_words: int = 10,
    batch_size: int = 4_096,
) -> PostDedupIndex:
    """Stream ``posts.parquet`` in bounded slices to construct a ``PostDedupIndex`` within < 20 MB RAM.

    Input:
        dataset (PostCommentDataset): Open lazy ``PostCommentDataset``.
        n_posts (Optional[int]): Number of leading posts to index (None = ``manifest.posts_cursor``
            or ``dataset.num_posts`` when cursor is 0).
        min_meaningful_words (int): Passed to :func:`is_boilerplate_post` (default 4).
        max_template_words (int): Passed to :func:`is_boilerplate_post` (default 10).
        batch_size (int): Parquet row slice size per iteration (default 4096).

    Output:
        PostDedupIndex: Compact int32 index mapping all ``n_posts`` to boilerplate (``-2``) or
        unique content units ``0 .. n_unique_valid - 1``.

    Logic:
        1. Determine ``total`` posts and allocate ``post_to_global_unit = np.full(total, -2, int32)``.
        2. Stream ``dataset.read_post_slice(s, e, columns=['content'])`` in ``batch_size`` chunks:
           - Skip posts where :func:`is_boilerplate_post` is True (remains ``-2``).
           - Compute 8-byte ``blake2b`` digest of :func:`canonicalize_for_dedup`; assign an existing
             or new unit ID, recording earliest ``post_idx`` and incrementing global multiplicity.
        3. Discard temporary digest dict, pack ``unit_rep_post_idx`` and ``unit_global_counts``
           as ``int32`` arrays, and return :class:`PostDedupIndex`.
    """
    max_avail = int(dataset.manifest.posts_cursor) if dataset.manifest.posts_cursor > 0 else dataset.num_posts
    total = max_avail if n_posts is None else min(int(n_posts), max_avail)
    post_to_unit = np.full(total, BOILERPLATE_LABEL, dtype=np.int32)
    digest_to_unit: dict[bytes, int] = {}
    rep_indices: list[int] = []
    unit_counts: list[int] = []
    n_boilerplate = 0

    for s in range(0, total, batch_size):
        e = min(s + batch_size, total)
        cols = dataset.read_post_slice(s, e, columns=["content"])
        for off, raw_txt in enumerate(cols["content"]):
            if is_boilerplate_post(
                raw_txt,
                min_meaningful_words=min_meaningful_words,
                max_template_words=max_template_words,
            ):
                n_boilerplate += 1
                continue
            canon = canonicalize_for_dedup(raw_txt)
            if not canon:
                n_boilerplate += 1
                continue
            digest = hashlib.blake2b(canon.encode("utf-8"), digest_size=8).digest()
            uid = digest_to_unit.get(digest)
            if uid is None:
                uid = len(rep_indices)
                digest_to_unit[digest] = uid
                rep_indices.append(s + off)
                unit_counts.append(1)
            else:
                unit_counts[uid] += 1
            post_to_unit[s + off] = uid

    digest_to_unit.clear()
    n_valid = total - n_boilerplate
    n_unique = len(rep_indices)
    n_reposts = n_valid - n_unique

    return PostDedupIndex(
        n_posts=total,
        n_boilerplate=n_boilerplate,
        n_valid=n_valid,
        n_unique_valid=n_unique,
        n_exact_reposts=n_reposts,
        post_to_global_unit=post_to_unit,
        unit_rep_post_idx=np.asarray(rep_indices, dtype=np.int32),
        unit_global_counts=np.asarray(unit_counts, dtype=np.int32),
    )
