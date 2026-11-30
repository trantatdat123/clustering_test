"""One-Pass Sentiment Distribution Enhanced DPMM (Liu, Chen & He, CCL 2022).

Implementation of the **SDE-DPMM** short-text stream clustering algorithm built
on top of ``BaseClusterer`` and ``ClustererFactory``. Combines a collapsed
Dirichlet-Multinomial word model (Eq. 13) with a continuous 1D Gaussian-NiChi2
sentiment model yielding a closed-form Student-t predictive density (Eq. 11-12).
All scoring runs in log-space with O(1) Welford updates, read-only inference via
``predict_one()``, and optional periodic cluster maintenance for long streams.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import math
import re
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.metrics import (
    completeness_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
)

from .base import BaseClusterer, ClusterEventBus, ClustererFactory

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)

# Lightweight bilingual (EN + VI) sentiment and negation lexicons for offline scoring
_DEFAULT_POS_WORDS: Set[str] = {
    "good", "great", "excellent", "awesome", "amazing", "love", "like", "happy",
    "support", "approve", "wonderful", "best", "positive", "helpful", "success",
    "fair", "effective", "brilliant", "fantastic", "win", "beneficial", "glad",
    "tốt", "tuyệt", "tuyệt_vời", "thích", "yêu", "ủng_hộ", "hài_lòng", "xuất_sắc",
    "tích_cực", "hiệu_quả", "hay", "đẹp", "đúng", "hợp_lý", "vui",
}
_DEFAULT_NEG_WORDS: Set[str] = {
    "bad", "terrible", "awful", "horrible", "hate", "dislike", "angry", "sad",
    "oppose", "reject", "worst", "negative", "useless", "fail", "failure",
    "unfair", "broken", "disaster", "corrupt", "harmful", "poor", "stupid",
    "tệ", "xấu", "ghét", "phản_đối", "thất_vọng", "kém", "tiêu_cực", "sai",
    "vô_lý", "bất_công", "hỏng", "chán", "buồn", "giận", "tồi",
}
_NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nor", "hardly", "dont", "doesn", "didnt",
    "không", "chẳng", "chả", "chưa", "đừng", "khỏi",
}


# ======================================================================
# Layer 0: Configuration & Core Mathematical Primitives
# ======================================================================


@dataclass
class SDEConfig:
    """Validated hyperparameter configuration for One-Pass SDE-DPMM.

    Input (Fields):
        alpha (float): Dirichlet Process concentration parameter (> 0, default 0.002).
        beta (float): Symmetric Dirichlet word prior (> 0, default 0.0004).
        m0 (float): Prior sentiment mean m_0 (default 0.0).
        lambda0 (float): Prior mean precision parameter (> 0, default 1.0).
        v0 (float): Prior Ni-Chi2 degrees of freedom (> 0, default 1.0).
        eps0 (float): Prior sentiment scale parameter eps_0 (> 0, default 0.01).
        sentiment_weight (float): Weight on the sentiment log-likelihood (>= 0; 0.0 disables sentiment).
        assignment_mode (Literal["argmax", "sample"]): Cluster assignment strategy.
        min_eps2 (float): Variance floor preventing numerical collapse (> 0).
        idle_ttl (Optional[int]): Max idle steps before eligible small clusters are pruned.
        min_cluster_size_for_prune (int): Max document count eligible for idle_ttl pruning.
        max_clusters (Optional[int]): Hard cap on active clusters when maintenance runs.
        maintenance_interval (int): Maintenance check interval in documents (>= 1).
        seed (Optional[int]): Random seed used when assignment_mode="sample".

    Output:
        Derived attribute ``eps0_sq = max(eps0 ** 2, min_eps2)``.

    Raises:
        ValueError: If any hyperparameter lies outside its valid domain.
    """

    alpha: float = 0.002
    beta: float = 0.0004
    m0: float = 0.0
    lambda0: float = 1.0
    v0: float = 1.0
    eps0: float = 0.01
    sentiment_weight: float = 1.0
    assignment_mode: Literal["argmax", "sample"] = "argmax"
    min_eps2: float = 1e-12
    idle_ttl: Optional[int] = None
    min_cluster_size_for_prune: int = 1
    max_clusters: Optional[int] = None
    maintenance_interval: int = 500
    seed: Optional[int] = 42
    eps0_sq: float = field(init=False)

    def __post_init__(self) -> None:
        """Validate all hyperparameters and precompute eps0_sq."""
        for name, val in (
            ("alpha", self.alpha),
            ("beta", self.beta),
            ("lambda0", self.lambda0),
            ("v0", self.v0),
            ("eps0", self.eps0),
            ("min_eps2", self.min_eps2),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val}.")
        if not math.isfinite(self.m0):
            raise ValueError(f"m0 must be finite, got {self.m0}.")
        if not math.isfinite(self.sentiment_weight) or self.sentiment_weight < 0.0:
            raise ValueError(
                f"sentiment_weight must be finite and >= 0, got {self.sentiment_weight}."
            )
        if self.assignment_mode not in ("argmax", "sample"):
            raise ValueError(
                f"assignment_mode must be 'argmax' or 'sample', got {self.assignment_mode!r}."
            )
        if self.idle_ttl is not None and self.idle_ttl < 1:
            raise ValueError(f"idle_ttl must be None or >= 1, got {self.idle_ttl}.")
        if self.min_cluster_size_for_prune < 1:
            raise ValueError(
                f"min_cluster_size_for_prune must be >= 1, got {self.min_cluster_size_for_prune}."
            )
        if self.max_clusters is not None and self.max_clusters < 1:
            raise ValueError(
                f"max_clusters must be None or >= 1, got {self.max_clusters}."
            )
        if self.maintenance_interval < 1:
            raise ValueError(
                f"maintenance_interval must be >= 1, got {self.maintenance_interval}."
            )
        self.eps0_sq = max(float(self.eps0) * float(self.eps0), float(self.min_eps2))


def simple_tokenize(
    text: str,
    *,
    lowercase: bool = True,
    stopwords: Optional[Set[str]] = None,
) -> List[str]:
    """Tokenize short text into words with Unicode NFC normalization and underscore-compound support.

    Input:
        text (str): Raw text string.
        lowercase (bool): Lowercase text prior to tokenization (default True).
        stopwords (Optional[Set[str]]): Optional set of stopwords to filter out.

    Output:
        List[str]: List of non-empty normalized tokens.
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFC", str(text))
    if lowercase:
        normalized = normalized.lower()
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: List[str] = []
    for tok in raw_tokens:
        if not tok.strip("_"):
            continue
        if stopwords is not None and tok in stopwords:
            continue
        tokens.append(tok)
    return tokens


def rising_log_factorial(base: float, count: int) -> float:
    """Compute ln(Gamma(base + count)) - ln(Gamma(base)) stably in log-space.

    Input:
        base (float): Strictly positive base value (> 0).
        count (int): Non-negative integer increment (>= 0).

    Output:
        float: Log rising factorial value (0.0 when count == 0).

    Raises:
        ValueError: If base <= 0 or count < 0.
    """
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError(f"base must be finite and > 0, got {base}.")
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}.")
    if count == 0:
        return 0.0
    # Fast O(1) paths for count == 1 or 2 (covering >95% of tokens in short texts)
    if count == 1:
        return math.log(base)
    if count == 2:
        return math.log(base * (base + 1.0))
    return math.lgamma(base + float(count)) - math.lgamma(base)


def log_student_t_1d(x: float, df: float, loc: float, scale: float) -> float:
    """Evaluate 1D Student-t log probability density using stdlib C math.lgamma.

    Matches ``scipy.stats.t.logpdf(x, df=df, loc=loc, scale=scale)`` to < 1e-14
    while avoiding per-scalar SciPy array dispatch overhead.

    Input:
        x (float): Sentiment score s_i to evaluate.
        df (float): Degrees of freedom v_n (> 0).
        loc (float): Location parameter m_n.
        scale (float): Scale parameter tau_n = sqrt((1 + lam_n) * eps2_n / lam_n) (> 0).

    Output:
        float: Log Student-t density at x.

    Raises:
        ValueError: If df <= 0, scale <= 0, or any argument is non-finite.
    """
    if not (
        math.isfinite(x)
        and math.isfinite(df)
        and math.isfinite(loc)
        and math.isfinite(scale)
    ):
        raise ValueError("All arguments to log_student_t_1d must be finite.")
    if df <= 0.0:
        raise ValueError(f"df must be > 0, got {df}.")
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}.")

    z = (x - loc) / scale
    half_df = 0.5 * df
    half_df_p1 = 0.5 * (df + 1.0)
    return (
        math.lgamma(half_df_p1)
        - math.lgamma(half_df)
        - 0.5 * math.log(df * math.pi)
        - math.log(scale)
        - half_df_p1 * math.log1p((z * z) / df)
    )


# ======================================================================
# Layer 1: Sentiment Scorer Protocol & Implementations
# ======================================================================


@runtime_checkable
class SentimentScorer(Protocol):
    """Protocol for any sentiment intensity extractor mapping raw text to a real score."""

    def score(self, text: str) -> float:
        """Compute a continuous sentiment intensity score for the input text.

        Input:
            text (str): Raw text string.

        Output:
            float: Continuous sentiment score (typically in [-1.0, 1.0]).
        """
        ...


class VaderSentimentScorer:
    """NLTK VADER sentiment scorer returning the compound polarity score (Section 5.1.1).

    Lazily initializes ``SentimentIntensityAnalyzer`` so importing this module
    never fails in offline environments without ``vader_lexicon`` downloaded.
    """

    def __init__(self) -> None:
        """Load NLTK SentimentIntensityAnalyzer from the local vader_lexicon resource.

        Output:
            None.

        Raises:
            RuntimeError: If ``nltk`` is not installed or ``vader_lexicon`` is missing locally.
        """
        try:
            from nltk.sentiment import SentimentIntensityAnalyzer
        except ImportError as exc:
            raise RuntimeError(
                "VaderSentimentScorer requires 'nltk'. Install it with `pip install nltk`."
            ) from exc
        try:
            self._analyzer = SentimentIntensityAnalyzer()
        except LookupError as exc:
            raise RuntimeError(
                "NLTK resource 'vader_lexicon' not found locally. "
                "Download it via `python -c \"import nltk; nltk.download('vader_lexicon')\"` "
                "or use LexiconSentimentScorer / PrecomputedSentimentScorer offline."
            ) from exc

    def score(self, text: str) -> float:
        """Return VADER compound sentiment score in [-1.0, 1.0].

        Input:
            text (str): Input text string.

        Output:
            float: Compound sentiment score in [-1.0, 1.0] (0.0 for empty text).
        """
        if not text:
            return 0.0
        return float(self._analyzer.polarity_scores(str(text))["compound"])


class LexiconSentimentScorer:
    """Lightweight offline lexicon sentiment scorer (EN/VI words + negation handling)."""

    def __init__(
        self,
        pos_words: Optional[Iterable[str]] = None,
        neg_words: Optional[Iterable[str]] = None,
        *,
        scale: float = 1.0,
    ) -> None:
        """Initialize the offline lexicon scorer with positive/negative word sets.

        Input:
            pos_words (Optional[Iterable[str]]): Positive lexicon (defaults to built-in EN+VI set).
            neg_words (Optional[Iterable[str]]): Negative lexicon (defaults to built-in EN+VI set).
            scale (float): Output range bound [-scale, scale] (> 0, default 1.0).

        Output:
            None.
        """
        if scale <= 0.0 or not math.isfinite(scale):
            raise ValueError(f"scale must be finite and > 0, got {scale}.")
        self._pos: Set[str] = (
            set(_DEFAULT_POS_WORDS)
            if pos_words is None
            else {w.lower() for w in pos_words}
        )
        self._neg: Set[str] = (
            set(_DEFAULT_NEG_WORDS)
            if neg_words is None
            else {w.lower() for w in neg_words}
        )
        self._scale: float = float(scale)

    def score(self, text: str) -> float:
        """Compute a smoothly normalized sentiment score in [-scale, scale] with negation flipping.

        Input:
            text (str): Input text string.

        Output:
            float: Sentiment score in [-scale, scale].
        """
        tokens = simple_tokenize(text, lowercase=True)
        if not tokens:
            return 0.0

        pos_hits = 0.0
        neg_hits = 0.0
        negated = False
        for tok in tokens:
            if tok in _NEGATION_WORDS:
                negated = True
                continue
            if tok in self._pos:
                if negated:
                    neg_hits += 1.0
                else:
                    pos_hits += 1.0
                negated = False
            elif tok in self._neg:
                if negated:
                    pos_hits += 1.0
                else:
                    neg_hits += 1.0
                negated = False
            else:
                negated = False

        total = pos_hits + neg_hits
        if total == 0.0:
            return 0.0
        raw_score = (pos_hits - neg_hits) / math.sqrt(total + 1.0)
        return float(max(-self._scale, min(self._scale, raw_score * self._scale)))


class PrecomputedSentimentScorer:
    """Lookup scorer for sentiment scores precomputed by external models (e.g. PhoBERT)."""

    def __init__(
        self,
        mapping: Mapping[str, float],
        *,
        default: float = 0.0,
    ) -> None:
        """Initialize the precomputed text-to-sentiment lookup table.

        Input:
            mapping (Mapping[str, float]): Dictionary mapping text strings to scores.
            default (float): Fallback score for unseen text strings.

        Output:
            None.
        """
        if not math.isfinite(default):
            raise ValueError(f"default sentiment must be finite, got {default}.")
        self._mapping: Dict[str, float] = {str(k): float(v) for k, v in mapping.items()}
        self._default: float = float(default)

    def score(self, text: str) -> float:
        """Look up the precomputed sentiment score for the given text.

        Input:
            text (str): Text key to look up.

        Output:
            float: Stored sentiment score or the configured default.
        """
        return float(self._mapping.get(str(text), self._default))


# ======================================================================
# Layer 2: Ni-Chi2 Sentiment Posterior & Opinion Cluster State
# ======================================================================


@dataclass
class SentimentPosterior:
    """Tracks O(1) Welford statistics and Normal-inverse-chi-squared posterior parameters."""

    m_n: float = 0.0
    lambda_n: float = 1.0
    v_n: float = 1.0
    eps2_n: float = 1e-4
    n_docs: int = 0
    mean_s: float = 0.0
    m2_s: float = 0.0

    @classmethod
    def from_prior(
        cls,
        m0: float,
        lambda0: float,
        v0: float,
        eps0_sq: float,
    ) -> SentimentPosterior:
        """Construct an empty posterior initialized at the Ni-Chi2 prior Psi_0.

        Input:
            m0 (float): Prior mean.
            lambda0 (float): Prior precision (> 0).
            v0 (float): Prior degrees of freedom (> 0).
            eps0_sq (float): Squared prior scale (> 0).

        Output:
            SentimentPosterior: Prior-initialized posterior with n_docs = 0.
        """
        return cls(
            m_n=float(m0),
            lambda_n=float(lambda0),
            v_n=float(v0),
            eps2_n=float(eps0_sq),
            n_docs=0,
            mean_s=0.0,
            m2_s=0.0,
        )

    def predictive_scale(self, min_eps2: float = 1e-12) -> float:
        """Compute Student-t predictive scale tau_n = sqrt((1 + lambda_n) * eps2_n / lambda_n) (Eq. 11).

        Input:
            min_eps2 (float): Variance floor preventing zero scale (> 0).

        Output:
            float: Strictly positive scale parameter tau_n.
        """
        safe_eps2 = max(self.eps2_n, min_eps2)
        return math.sqrt((1.0 + self.lambda_n) * safe_eps2 / self.lambda_n)

    def log_predictive(self, s_i: float, min_eps2: float = 1e-12) -> float:
        """Evaluate posterior predictive Student-t log density for sentiment score s_i (Eq. 11).

        Input:
            s_i (float): Observed sentiment score.
            min_eps2 (float): Variance floor (> 0).

        Output:
            float: Log density log t_{v_n}(s_i | m_n, tau_n).
        """
        tau = self.predictive_scale(min_eps2=min_eps2)
        return log_student_t_1d(s_i, df=self.v_n, loc=self.m_n, scale=tau)

    def update(
        self,
        s_i: float,
        m0: float,
        lambda0: float,
        v0: float,
        eps0_sq: float,
        min_eps2: float = 1e-12,
    ) -> None:
        """Update Welford statistics and all four Ni-Chi2 posterior parameters in O(1) (corrected Eq. 12).

        Input:
            s_i (float): New sentiment score assigned to this cluster.
            m0, lambda0, v0, eps0_sq (float): Ni-Chi2 prior hyperparameters Psi_0.
            min_eps2 (float): Variance floor applied to eps2_n (> 0).

        Output:
            None (mutates posterior parameters in-place).
        """
        self.n_docs += 1
        # O(1) online Welford update for mean_s and sum of squared deviations sum (s_j - s_bar)^2
        delta = s_i - self.mean_s
        self.mean_s += delta / float(self.n_docs)
        # Clamp >= 0.0 to guard against tiny negative floating-point noise (-1e-16)
        self.m2_s = max(0.0, self.m2_s + delta * (s_i - self.mean_s))

        # Eq. (12) per Murphy (2012), correcting the missing square in the paper
        n = float(self.n_docs)
        self.lambda_n = lambda0 + n
        self.m_n = (lambda0 * m0 + n * self.mean_s) / self.lambda_n
        self.v_n = v0 + n
        vn_eps2 = (
            v0 * eps0_sq
            + self.m2_s
            + (n * lambda0 / self.lambda_n) * ((m0 - self.mean_s) ** 2)
        )
        self.eps2_n = max(vn_eps2 / self.v_n, min_eps2)

    def clone(self) -> SentimentPosterior:
        """Return an independent copy of this SentimentPosterior.

        Output:
            SentimentPosterior: Deep copy with identical state.
        """
        return SentimentPosterior(
            m_n=self.m_n,
            lambda_n=self.lambda_n,
            v_n=self.v_n,
            eps2_n=self.eps2_n,
            n_docs=self.n_docs,
            mean_s=self.mean_s,
            m2_s=self.m2_s,
        )


@dataclass
class SDEClusterState:
    """Complete statistical summary of an opinion cluster (sparse word counts + Ni-Chi2 sentiment)."""

    cluster_id: int
    sentiment: SentimentPosterior
    created_at: int
    last_updated: int
    n_docs: int = 0
    n_words: int = 0
    word_freq: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def add_document(
        self,
        word_counts: Mapping[str, int],
        doc_len: int,
        sentiment_score: float,
        cfg: SDEConfig,
        timestamp: int,
    ) -> None:
        """Absorb a new document into this cluster, updating word counts and sentiment posterior.

        Input:
            word_counts (Mapping[str, int]): Term-frequency map of the document.
            doc_len (int): Total token count L >= 0.
            sentiment_score (float): Continuous sentiment score of the document.
            cfg (SDEConfig): Model prior configuration.
            timestamp (int): Current stream step t.

        Output:
            None (mutates cluster state in-place).
        """
        self.n_docs += 1
        self.n_words += int(doc_len)
        self.last_updated = int(timestamp)
        for w, cnt in word_counts.items():
            self.word_freq[w] += int(cnt)
        self.sentiment.update(
            s_i=sentiment_score,
            m0=cfg.m0,
            lambda0=cfg.lambda0,
            v0=cfg.v0,
            eps0_sq=cfg.eps0_sq,
            min_eps2=cfg.min_eps2,
        )

    def top_words(self, top_n: int = 10) -> List[Tuple[str, int]]:
        """Return the top_n most frequent words in this cluster in deterministic order.

        Input:
            top_n (int): Maximum number of words to return (>= 1, default 10).

        Output:
            List[Tuple[str, int]]: List of (word, frequency) pairs sorted descending by count.
        """
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}.")
        ranked = sorted(self.word_freq.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(w, int(cnt)) for w, cnt in ranked[:top_n]]

    def clone(self) -> SDEClusterState:
        """Return an independent deep copy of this cluster state.

        Output:
            SDEClusterState: Cloned cluster state with isolated word_freq and sentiment.
        """
        wf_copy: Dict[str, int] = defaultdict(int, self.word_freq)
        return SDEClusterState(
            cluster_id=self.cluster_id,
            sentiment=self.sentiment.clone(),
            created_at=self.created_at,
            last_updated=self.last_updated,
            n_docs=self.n_docs,
            n_words=self.n_words,
            word_freq=wf_copy,
        )


# ======================================================================
# Layer 3: Streaming SDEDPMM Model (BaseClusterer & ClustererFactory)
# ======================================================================


@ClustererFactory.register("sde_dpmm", "sdedpmm")
class SDEDPMM(BaseClusterer):
    """One-Pass Sentiment Distribution Enhanced DPMM (Liu, Chen & He, CCL 2022).

    Subclasses ``BaseClusterer`` and registers with ``ClustererFactory`` under
    ``"sde_dpmm"`` and ``"sdedpmm"``. Supports single-pass streaming updates over
    tokenized or raw text inputs, read-only ``predict_one()`` inference, and
    optional cluster maintenance (``idle_ttl`` / ``max_clusters``).
    """

    def __init__(
        self,
        config: Optional[SDEConfig] = None,
        *,
        alpha: float = 0.002,
        beta: float = 0.0004,
        m0: float = 0.0,
        lambda0: float = 1.0,
        v0: float = 1.0,
        eps0: float = 0.01,
        sentiment_weight: float = 1.0,
        assignment_mode: Literal["argmax", "sample"] = "argmax",
        min_eps2: float = 1e-12,
        idle_ttl: Optional[int] = None,
        min_cluster_size_for_prune: int = 1,
        max_clusters: Optional[int] = None,
        maintenance_interval: int = 500,
        seed: Optional[int] = 42,
        sentiment_scorer: Optional[SentimentScorer] = None,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        event_bus: Optional[ClusterEventBus] = None,
    ) -> None:
        """Initialize SDEDPMM from an SDEConfig or individual keyword hyperparameters.

        Input:
            config (Optional[SDEConfig]): Prebuilt configuration object (takes precedence if given).
            alpha..seed: Hyperparameters corresponding to ``SDEConfig`` fields.
            sentiment_scorer (Optional[SentimentScorer]): Sentiment extractor for raw text inputs
                (defaults to offline ``LexiconSentimentScorer()``).
            tokenizer (Optional[Callable[[str], List[str]]]): Tokenizer for raw text (default ``simple_tokenize``).
            event_bus (Optional[ClusterEventBus]): Event bus for observing cluster lifecycle events.

        Output:
            None.
        """
        super().__init__(event_bus=event_bus)

        self.cfg: SDEConfig = (
            config
            if config is not None
            else SDEConfig(
                alpha=alpha,
                beta=beta,
                m0=m0,
                lambda0=lambda0,
                v0=v0,
                eps0=eps0,
                sentiment_weight=sentiment_weight,
                assignment_mode=assignment_mode,
                min_eps2=min_eps2,
                idle_ttl=idle_ttl,
                min_cluster_size_for_prune=min_cluster_size_for_prune,
                max_clusters=max_clusters,
                maintenance_interval=maintenance_interval,
                seed=seed,
            )
        )
        self.sentiment_scorer: SentimentScorer = (
            sentiment_scorer if sentiment_scorer is not None else LexiconSentimentScorer()
        )
        self.tokenizer: Callable[[str], List[str]] = (
            tokenizer if tokenizer is not None else simple_tokenize
        )
        self.rng: np.random.Generator = np.random.default_rng(self.cfg.seed)

        # Streaming state and active opinion clusters
        self.clusters: List[SDEClusterState] = []
        self.vocab: Set[str] = set()
        self._vocab_counts: Counter[str] = Counter()
        self.total_docs: int = 0
        self._active_docs: int = 0
        self._next_cluster_id: int = 0
        self._prior_sentiment: SentimentPosterior = SentimentPosterior.from_prior(
            m0=self.cfg.m0,
            lambda0=self.cfg.lambda0,
            v0=self.cfg.v0,
            eps0_sq=self.cfg.eps0_sq,
        )

    @property
    def n_clusters(self) -> int:
        """Return the current number of active opinion clusters.

        Output:
            int: Active cluster count K.
        """
        return len(self.clusters)

    @property
    def vocab_size(self) -> int:
        """Return the current active vocabulary size |V|.

        Output:
            int: Number of unique words tracked in the vocabulary.
        """
        return len(self.vocab)

    def _normalize_tokens(self, tokens: Sequence[Any]) -> Tuple[Counter[str], int]:
        """Convert a token sequence into a Counter[str] term-frequency map and length L.

        Input:
            tokens (Sequence[Any]): Pre-tokenized sequence (rejects raw str/bytes).

        Output:
            Tuple[Counter[str], int]: ``(word_counts, doc_len)``.

        Raises:
            TypeError: If raw ``str`` or ``bytes`` is passed instead of a token sequence.
        """
        if isinstance(tokens, (str, bytes)):
            raise TypeError(
                "Expected a sequence of tokens (e.g. list[str]), got raw str/bytes. "
                "Use process_text() or predict() for raw text strings."
            )
        counts: Counter[str] = Counter()
        doc_len = 0
        for tok in tokens:
            s_tok = str(tok)
            if s_tok:
                counts[s_tok] += 1
                doc_len += 1
        return counts, doc_len

    def _compute_log_word_scores(
        self,
        word_counts: Mapping[str, int],
        doc_len: int,
        vocab_size: int,
    ) -> Tuple[List[float], float]:
        """Compute log word predictive probabilities (Eq. 13) for K existing + 1 new cluster via sparse S_0 deltas.

        Precomputes the zero-count baseline sum S_0 once per document, then adds sparse
        corrections only for tokens that actually appear in cluster k (f_k^(w) > 0).

        Input:
            word_counts (Mapping[str, int]): Term-frequency map of the document.
            doc_len (int): Document length L.
            vocab_size (int): Effective vocabulary size |V| (including current document words).

        Output:
            Tuple[List[float], float]: ``(existing_log_w, new_log_w)`` for existing and new clusters.
        """
        n_existing = len(self.clusters)
        if doc_len == 0 or vocab_size == 0:
            return [0.0] * n_existing, 0.0

        beta = self.cfg.beta
        v_beta = float(vocab_size) * beta

        # Precompute baseline S_0 = sum_w [ln Gamma(beta + cnt) - ln Gamma(beta)] once per document
        delta0_map: Dict[str, float] = {}
        s0 = 0.0
        for w, cnt in word_counts.items():
            d0 = rising_log_factorial(beta, cnt)
            delta0_map[w] = d0
            s0 += d0

        # New cluster predictive word probability (f_new^(w) = 0, N_new = 0)
        new_log_w = s0 - rising_log_factorial(v_beta, doc_len)

        # Existing clusters: add sparse delta corrections only where f_kw > 0
        existing_log_w: List[float] = []
        items = list(word_counts.items())
        for cluster in self.clusters:
            freq_k = cluster.word_freq
            log_num = s0
            for w, cnt in items:
                f_kw = freq_k.get(w, 0)
                if f_kw > 0:
                    log_num += rising_log_factorial(float(f_kw) + beta, cnt) - delta0_map[w]
            log_den = rising_log_factorial(float(cluster.n_words) + v_beta, doc_len)
            existing_log_w.append(log_num - log_den)

        return existing_log_w, new_log_w

    def _score_candidates(
        self,
        word_counts: Mapping[str, int],
        doc_len: int,
        sentiment_score: float,
        vocab_size: int,
    ) -> np.ndarray:
        """Compute unnormalized log posterior scores of shape (K + 1,) for existing + new clusters.

        Combines the streaming CRP prior (Eq. 9), Dirichlet-Multinomial word likelihood
        (Eq. 13), and weighted Student-t sentiment likelihood (Eq. 11).

        Input:
            word_counts (Mapping[str, int]): Term-frequency map of the document.
            doc_len (int): Document length L.
            sentiment_score (float): Finite sentiment score.
            vocab_size (int): Effective vocabulary size |V|.

        Output:
            np.ndarray: 1D float64 array of shape (K + 1,), with index K for the new cluster.

        Raises:
            ValueError: If sentiment_score is NaN or Inf.
        """
        if not math.isfinite(sentiment_score):
            raise ValueError(f"sentiment_score must be finite, got {sentiment_score}.")

        K = len(self.clusters)
        alpha = self.cfg.alpha
        w_s = self.cfg.sentiment_weight
        min_eps2 = self.cfg.min_eps2

        # Normalize CRP using active docs: when no pruning occurs, n_act = t - 1 => D_crp = t + alpha*t - 1
        n_act = float(self._active_docs)
        denom_crp = n_act + alpha * (n_act + 1.0)
        log_denom_crp = math.log(denom_crp)

        existing_log_w, new_log_w = self._compute_log_word_scores(
            word_counts, doc_len, vocab_size
        )

        log_scores = np.empty(K + 1, dtype=np.float64)
        for idx, cluster in enumerate(self.clusters):
            log_crp = math.log(float(cluster.n_docs)) - log_denom_crp
            log_s = (
                cluster.sentiment.log_predictive(sentiment_score, min_eps2=min_eps2)
                if w_s > 0.0
                else 0.0
            )
            log_scores[idx] = log_crp + existing_log_w[idx] + w_s * log_s

        log_crp_new = math.log(alpha * (n_act + 1.0)) - log_denom_crp
        log_s_new = (
            self._prior_sentiment.log_predictive(sentiment_score, min_eps2=min_eps2)
            if w_s > 0.0
            else 0.0
        )
        log_scores[K] = log_crp_new + new_log_w + w_s * log_s_new
        return log_scores

    def _select_cluster_index(self, log_scores: np.ndarray) -> int:
        """Select the winning candidate index in [0, K] via greedy argmax or probabilistic sampling.

        Input:
            log_scores (np.ndarray): Candidate log-score vector of shape (K + 1,).

        Output:
            int: Winning candidate index (K denotes creating a new cluster).
        """
        if self.cfg.assignment_mode == "argmax":
            return int(np.argmax(log_scores))

        log_norm = float(logsumexp(log_scores))
        probs = np.exp(log_scores - log_norm)
        u = float(self.rng.random())
        idx = int(np.searchsorted(np.cumsum(probs), u, side="right"))
        return min(idx, int(log_scores.shape[0]) - 1)

    def _should_maintain(self) -> bool:
        """Determine whether cluster maintenance should run at the current stream step.

        Output:
            bool: True when max_clusters is exceeded or the idle_ttl check interval is reached.
        """
        if self.cfg.max_clusters is not None and len(self.clusters) > self.cfg.max_clusters:
            return True
        if (
            self.cfg.idle_ttl is not None
            and self.total_docs % self.cfg.maintenance_interval == 0
        ):
            return True
        return False

    def _maintain(self) -> int:
        """Prune idle or excess clusters and synchronize active document and vocabulary counts.

        Preserves permanent monotonic ``cluster_id`` values on all surviving clusters to
        prevent label collisions across the stream history.

        Output:
            int: Number of clusters pruned during this maintenance pass.
        """
        pruned: List[SDEClusterState] = []
        kept: List[SDEClusterState] = []

        # 1. Prune stale small clusters exceeding idle_ttl
        if self.cfg.idle_ttl is not None:
            for cluster in self.clusters:
                idle_age = self.total_docs - cluster.last_updated
                if (
                    idle_age > self.cfg.idle_ttl
                    and cluster.n_docs <= self.cfg.min_cluster_size_for_prune
                ):
                    pruned.append(cluster)
                else:
                    kept.append(cluster)
        else:
            kept = list(self.clusters)

        # 2. Enforce hard max_clusters cap by keeping largest and most recently updated clusters
        if self.cfg.max_clusters is not None and len(kept) > self.cfg.max_clusters:
            ranked = sorted(
                kept,
                key=lambda c: (c.n_docs, c.last_updated, -c.cluster_id),
                reverse=True,
            )
            pruned.extend(ranked[self.cfg.max_clusters :])
            # Keep surviving clusters ordered by ascending cluster_id
            kept = sorted(ranked[: self.cfg.max_clusters], key=lambda c: c.cluster_id)

        if not pruned:
            return 0

        # 3. Decrement active document total and prune orphaned words from the active vocabulary
        for cluster in pruned:
            self._active_docs -= cluster.n_docs
            for w, cnt in cluster.word_freq.items():
                new_cnt = self._vocab_counts[w] - cnt
                if new_cnt <= 0:
                    self._vocab_counts.pop(w, None)
                    self.vocab.discard(w)
                else:
                    self._vocab_counts[w] = new_cnt

        self._active_docs = max(0, self._active_docs)
        self.clusters = kept

        self.event_bus.emit(
            "clusters_maintained",
            {
                "pruned": len(pruned),
                "remaining": len(self.clusters),
                "t": self.total_docs,
                "vocab_size": len(self.vocab),
            },
        )
        return len(pruned)

    def partial_fit_predict_one(
        self,
        tokens: Sequence[Any],
        sentiment_score: float,
    ) -> int:
        """Process one tokenized document with its sentiment score in a single online pass.

        Expands the vocabulary before scoring, assigns to the optimal existing or newly
        allocated cluster, updates word and Ni-Chi2 posteriors, and runs maintenance if due.

        Input:
            tokens (Sequence[Any]): Token list for document d_t (empty list [] is allowed).
            sentiment_score (float): Finite continuous sentiment score s_t.

        Output:
            int: Permanent ``cluster_id`` assigned to document d_t.

        Raises:
            TypeError: If raw ``str`` is passed instead of a token sequence.
            ValueError: If ``sentiment_score`` is NaN or Inf.
        """
        word_counts, doc_len = self._normalize_tokens(tokens)
        s_val = float(sentiment_score)
        if not math.isfinite(s_val):
            raise ValueError(f"sentiment_score must be finite, got {sentiment_score}.")

        self.total_docs += 1
        # Update global vocabulary V BEFORE scoring all K + 1 candidates
        if word_counts:
            self.vocab.update(word_counts.keys())

        if not self.clusters:
            chosen_idx = 0
        else:
            log_scores = self._score_candidates(
                word_counts, doc_len, s_val, len(self.vocab)
            )
            chosen_idx = self._select_cluster_index(log_scores)

        is_new = chosen_idx == len(self.clusters)
        if is_new:
            cid = self._next_cluster_id
            self._next_cluster_id += 1
            target = SDEClusterState(
                cluster_id=cid,
                sentiment=self._prior_sentiment.clone(),
                created_at=self.total_docs,
                last_updated=self.total_docs,
            )
            self.clusters.append(target)
        else:
            target = self.clusters[chosen_idx]

        target.add_document(word_counts, doc_len, s_val, self.cfg, self.total_docs)
        self._active_docs += 1
        if word_counts:
            self._vocab_counts.update(word_counts)

        if is_new:
            self.event_bus.emit(
                "cluster_created",
                {"cluster_id": target.cluster_id, "t": self.total_docs},
            )
        self.event_bus.emit(
            "document_assigned",
            {
                "cluster_id": target.cluster_id,
                "is_new": is_new,
                "t": self.total_docs,
                "doc_len": doc_len,
                "sentiment": s_val,
            },
        )

        assigned_id = target.cluster_id
        if self._should_maintain():
            self._maintain()
        return assigned_id

    def process_document(
        self,
        words: Sequence[Any],
        sentiment: float,
    ) -> int:
        """Paper-aligned alias for ``partial_fit_predict_one(words, sentiment)``.

        Input:
            words (Sequence[Any]): Tokenized words of the document.
            sentiment (float): Continuous sentiment score of the document.

        Output:
            int: Assigned ``cluster_id``.
        """
        return self.partial_fit_predict_one(words, sentiment)

    def process_text(
        self,
        text: str,
        sentiment_score: Optional[float] = None,
    ) -> int:
        """End-to-end one-pass update for raw text (tokenizes and scores sentiment automatically).

        Input:
            text (str): Raw text string.
            sentiment_score (Optional[float]): Optional precomputed score (uses
                ``self.sentiment_scorer.score(text)`` when None).

        Output:
            int: Assigned ``cluster_id``.
        """
        tokens = self.tokenizer(text)
        s_val = (
            float(self.sentiment_scorer.score(text))
            if sentiment_score is None
            else float(sentiment_score)
        )
        return self.partial_fit_predict_one(tokens, s_val)

    def fit_predict_stream(self, stream: Iterable[Any]) -> np.ndarray:
        """Run one-pass online clustering over an entire stream and return assigned cluster IDs.

        Accepts stream items in any of three formats:
        - ``str``: raw text (auto-tokenized and sentiment-scored).
        - ``(str, float)``: raw text paired with a precomputed sentiment score.
        - ``(Sequence[Any], float)``: tokenized sequence paired with a sentiment score.

        Input:
            stream (Iterable[Any]): Incoming stream of documents.

        Output:
            np.ndarray: 1D int64 array of assigned ``cluster_id`` labels in arrival order.
        """
        labels: List[int] = []
        for item in stream:
            if isinstance(item, str):
                labels.append(self.process_text(item))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                first, s_val = item
                if isinstance(first, str):
                    labels.append(self.process_text(first, float(s_val)))
                else:
                    labels.append(self.partial_fit_predict_one(first, float(s_val)))
            else:
                raise ValueError(
                    "Each stream item must be a raw str or a 2-tuple (tokens_or_text, sentiment_score)."
                )
        return np.asarray(labels, dtype=np.int64)

    def predict_one(
        self,
        tokens: Sequence[Any],
        sentiment_score: float,
        *,
        allow_new_cluster: bool = False,
    ) -> int:
        """Predict cluster assignment in strict read-only mode without mutating model state.

        Input:
            tokens (Sequence[Any]): Tokenized query document.
            sentiment_score (float): Continuous query sentiment score.
            allow_new_cluster (bool): If True and the novel-cluster candidate wins, return
                ``-1`` (novel opinion detection); if False, assign to best existing cluster.

        Output:
            int: Predicted ``cluster_id``, or ``-1`` if empty model or novel opinion detected.
        """
        if not self.clusters:
            return -1
        word_counts, doc_len = self._normalize_tokens(tokens)
        s_val = float(sentiment_score)
        if not math.isfinite(s_val):
            raise ValueError(f"sentiment_score must be finite, got {sentiment_score}.")

        # Compute temporary effective |V_eff| for OOV words WITHOUT mutating self.vocab
        n_oov = sum(1 for w in word_counts if w not in self.vocab)
        v_eff = len(self.vocab) + n_oov
        log_scores = self._score_candidates(word_counts, doc_len, s_val, v_eff)

        if allow_new_cluster:
            best_idx = int(np.argmax(log_scores))
            if best_idx == len(self.clusters):
                return -1
            return self.clusters[best_idx].cluster_id

        best_existing = int(np.argmax(log_scores[:-1]))
        return self.clusters[best_existing].cluster_id

    def predict(
        self,
        x: Union[str, Sequence[Any]],
        sentiment_score: Optional[float] = None,
        *,
        allow_new_cluster: bool = False,
    ) -> int:
        """Read-only cluster prediction supporting both raw ``str`` text and token sequences.

        Input:
            x (Union[str, Sequence[Any]]): Raw text string or token sequence.
            sentiment_score (Optional[float]): Sentiment score (required for token sequences;
                auto-computed via ``sentiment_scorer`` for raw text when None).
            allow_new_cluster (bool): Return ``-1`` if the novel cluster candidate wins.

        Output:
            int: Predicted ``cluster_id`` or ``-1``.

        Raises:
            ValueError: If tokenized input is passed without ``sentiment_score``.
        """
        if isinstance(x, str):
            tokens = self.tokenizer(x)
            s_val = (
                float(self.sentiment_scorer.score(x))
                if sentiment_score is None
                else float(sentiment_score)
            )
            return self.predict_one(tokens, s_val, allow_new_cluster=allow_new_cluster)

        if sentiment_score is None:
            raise ValueError(
                "sentiment_score must be provided when calling predict() with tokenized input."
            )
        return self.predict_one(
            x, float(sentiment_score), allow_new_cluster=allow_new_cluster
        )

    def predict_batch(
        self,
        stream: Iterable[Any],
        *,
        allow_new_cluster: bool = False,
    ) -> np.ndarray:
        """Read-only batch prediction over a sequence or stream of query documents.

        Input:
            stream (Iterable[Any]): Items of form ``str``, ``(str, float)``, or ``(tokens, float)``.
            allow_new_cluster (bool): Return ``-1`` for queries detected as novel opinions.

        Output:
            np.ndarray: 1D int64 array of predicted labels.
        """
        preds: List[int] = []
        for item in stream:
            if isinstance(item, str):
                preds.append(self.predict(item, allow_new_cluster=allow_new_cluster))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                first, s_val = item
                preds.append(
                    self.predict(
                        first, float(s_val), allow_new_cluster=allow_new_cluster
                    )
                )
            else:
                raise ValueError(
                    "Each batch item must be a raw str or a 2-tuple (tokens_or_text, sentiment_score)."
                )
        return np.asarray(preds, dtype=np.int64)

    def get_cluster_summary(self, top_n_words: int = 10) -> List[Dict[str, Any]]:
        """Return a structured summary of top words and sentiment statistics for each active cluster.

        Input:
            top_n_words (int): Number of top keywords per cluster (>= 1, default 10).

        Output:
            List[Dict[str, Any]]: List of per-cluster summary dictionaries.
        """
        summary: List[Dict[str, Any]] = []
        for cluster in self.clusters:
            summary.append(
                {
                    "cluster_id": cluster.cluster_id,
                    "n_docs": cluster.n_docs,
                    "n_words": cluster.n_words,
                    "mean_sentiment": cluster.sentiment.mean_s,
                    "posterior_loc": cluster.sentiment.m_n,
                    "posterior_df": cluster.sentiment.v_n,
                    "predictive_scale": cluster.sentiment.predictive_scale(
                        min_eps2=self.cfg.min_eps2
                    ),
                    "top_words": cluster.top_words(top_n=top_n_words),
                    "created_at": cluster.created_at,
                    "last_updated": cluster.last_updated,
                }
            )
        return summary

    def get_state(self) -> Dict[str, Any]:
        """Export global model state per the ``BaseClusterer.get_state()`` contract.

        Output:
            Dict[str, Any]: Document counts, cluster count, vocabulary size, config, and summaries.
        """
        return {
            "total_docs": self.total_docs,
            "active_docs": self._active_docs,
            "n_clusters": len(self.clusters),
            "vocab_size": len(self.vocab),
            "params": asdict(self.cfg),
            "clusters": self.get_cluster_summary(top_n_words=5),
        }


# ======================================================================
# Layer 4: Opinion Clustering Evaluation Metrics
# ======================================================================


def clustering_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> float:
    """Compute permutation-invariant Clustering Accuracy via the Hungarian algorithm.

    Handles rectangular contingency matrices (K_pred != K_true) using
    ``scipy.optimize.linear_sum_assignment``.

    Input:
        y_true (Sequence[int]): Ground-truth cluster labels of length N >= 0.
        y_pred (Sequence[int]): Predicted cluster labels of length N >= 0.

    Output:
        float: Optimal one-to-one matching accuracy in [0.0, 1.0] (1.0 when N == 0).

    Raises:
        ValueError: If y_true and y_pred are not 1D or differ in length.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"y_true and y_pred must be 1D sequences of equal length, "
            f"got shapes {yt.shape} and {yp.shape}."
        )
    n_samples = int(yt.shape[0])
    if n_samples == 0:
        return 1.0

    _, yt_idx = np.unique(yt, return_inverse=True)
    _, yp_idx = np.unique(yp, return_inverse=True)
    n_true = int(yt_idx.max()) + 1
    n_pred = int(yp_idx.max()) + 1

    contingency = np.zeros((n_true, n_pred), dtype=np.int64)
    np.add.at(contingency, (yt_idx, yp_idx), 1)

    # Solve maximum-weight bipartite matching by minimizing (max - contingency)
    row_ind, col_ind = linear_sum_assignment(contingency.max() - contingency)
    matched = int(contingency[row_ind, col_ind].sum())
    return float(matched) / float(n_samples)


def evaluate_opinion_clustering(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, float]:
    """Compute the full CCL 2022 opinion clustering metric suite plus cluster counts.

    Input:
        y_true (Sequence[int]): Ground-truth cluster labels of length N >= 1.
        y_pred (Sequence[int]): Predicted cluster labels of length N >= 1.

    Output:
        Dict[str, float]: Dictionary with ``nmi``, ``accuracy``, ``fmi``, ``homogeneity``,
            ``completeness``, ``n_clusters_pred``, and ``n_clusters_true``.

    Raises:
        ValueError: If y_true/y_pred are empty or mismatched in length.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape[0] != yp.shape[0] or yt.shape[0] == 0:
        raise ValueError(
            f"y_true and y_pred must be non-empty 1D sequences of equal length, "
            f"got shapes {yt.shape} and {yp.shape}."
        )
    return {
        "nmi": float(normalized_mutual_info_score(yt, yp)),
        "accuracy": clustering_accuracy(yt, yp),
        "fmi": float(fowlkes_mallows_score(yt, yp)),
        "homogeneity": float(homogeneity_score(yt, yp)),
        "completeness": float(completeness_score(yt, yp)),
        "n_clusters_pred": float(np.unique(yp).size),
        "n_clusters_true": float(np.unique(yt).size),
    }
