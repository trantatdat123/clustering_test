"""Gaussian LDA (Das, Zaheer & Dyer, ACL-IJCNLP 2015).

Complete implementation of Collapsed Gibbs Sampling for the Gaussian LDA topic
model over continuous word embeddings, supporting two sampling modes:
- ``sampler="cholesky"``: O(M^2) rank-1 Cholesky updates over all K topics.
- ``sampler="alias_cholesky"``: combines the sparse K_d document branch with a
  Vose Alias Table and Metropolis-Hastings in O(K_d * M^2 + S_MH * M^2).

Supports both ``np.ndarray`` and ``torch.Tensor`` inputs, fixed-parameter
held-out inference via ``infer_document()`` (G-LDA fix, with OOV support), and
online mini-batch updates via ``partial_fit()`` (G-LDA online).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln, logsumexp, multigammaln
import torch

from .base import ClusterEventBus, ClustererFactory, GibbsClusterer

ArrayLike = Union[np.ndarray, torch.Tensor, Sequence[Any]]

_CHOLESKY_DOWNDATE_EPS = 1e-12
_LOG_PI = math.log(math.pi)


# ======================================================================
# Layer 0: Input Validation & Normalization Helpers
# ======================================================================


def _to_float64_2d(
    x: ArrayLike,
    *,
    name: str = "array",
    allow_empty_rows: bool = False,
) -> np.ndarray:
    """Convert a 2D matrix-like input to a C-contiguous float64 NumPy array and validate finiteness.

    Input:
        x (ArrayLike): 2D input (np.ndarray, torch.Tensor, sequence) of shape (N, M), M >= 1.
        name (str): Parameter name used in error messages.
        allow_empty_rows (bool): Allow N == 0 when True (default False).

    Output:
        np.ndarray: 2D C-contiguous float64 array of shape (N, M).

    Raises:
        ValueError: If not 2D, M < 1, empty rows disallowed, or contains NaN/Inf.
    """
    raw = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {arr.shape}.")
    if arr.shape[1] < 1:
        raise ValueError(f"{name} must have feature dim M >= 1, got shape {arr.shape}.")
    if not allow_empty_rows and arr.shape[0] < 1:
        raise ValueError(f"{name} must have at least 1 row, got shape {arr.shape}.")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return arr


def _to_float64_1d(
    x: ArrayLike,
    *,
    expected_dim: Optional[int] = None,
    name: str = "vector",
) -> np.ndarray:
    """Normalize a 1D vector-like input to a C-contiguous float64 NumPy array and validate finiteness.

    Input:
        x (ArrayLike): 1D vector (np.ndarray, torch.Tensor, sequence) of shape (D,), D >= 1.
        expected_dim (Optional[int]): Expected length to enforce if specified.
        name (str): Parameter name used in error messages.

    Output:
        np.ndarray: 1D C-contiguous float64 vector of shape (D,).

    Raises:
        ValueError: If not 1D, empty, mismatched with expected_dim, or contains NaN/Inf.
    """
    raw = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    vec = np.ascontiguousarray(raw, dtype=np.float64)
    if vec.ndim != 1 or vec.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {vec.shape}.")
    if expected_dim is not None and vec.shape[0] != expected_dim:
        raise ValueError(
            f"{name} must have length {expected_dim}, got {vec.shape[0]}."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    return vec


def _to_word_ids_1d(doc: ArrayLike, *, vocab_size: int) -> np.ndarray:
    """Normalize a 1D document of integer word IDs to int64 and validate vocabulary bounds.

    Input:
        doc (ArrayLike): 1D sequence/array/tensor of integer word IDs of length N_d >= 0.
        vocab_size (int): Current vocabulary size V >= 1.

    Output:
        np.ndarray: 1D C-contiguous int64 array of shape (N_d,) with values in [0, V - 1].

    Raises:
        ValueError: If vocab_size < 1, input is not 1D, dtype is non-integer, or IDs are out of range.
    """
    if vocab_size < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}.")
    raw = doc.detach().cpu().numpy() if isinstance(doc, torch.Tensor) else doc
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"Document word_ids must be 1D, got shape {arr.shape}.")
    if arr.size == 0:
        return np.empty((0,), dtype=np.int64)
    # Reject booleans or floating-point values silently coerced to integers
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(
            f"Document word_ids must have integer dtype, got {arr.dtype}."
        )
    ids = np.ascontiguousarray(arr, dtype=np.int64)
    if int(ids.min()) < 0 or int(ids.max()) >= vocab_size:
        raise ValueError(
            f"Document word_ids out of vocabulary range [0, {vocab_size - 1}]."
        )
    return ids


# ======================================================================
# Layer 1: Cholesky Rank-1 Ops & Multivariate-t Density (O(M^2) Primitives)
# ======================================================================


def cholesky_rank1_update(L: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Compute rank-1 Cholesky update: L_new @ L_new.T = L @ L.T + u @ u.T in O(M^2).

    Input:
        L (np.ndarray): Lower-triangular Cholesky factor of shape (M, M), float64, diag > 0.
        u (np.ndarray): Rank-1 update vector of shape (M,), float64.

    Output:
        np.ndarray: New lower-triangular Cholesky factor of shape (M, M), float64.

    Raises:
        ValueError: If shapes are invalid or any diagonal entry L[k, k] <= 0.
    """
    L_out = np.array(L, dtype=np.float64, copy=True)
    x = np.array(u, dtype=np.float64, copy=True)
    if L_out.ndim != 2 or L_out.shape[0] != L_out.shape[1] or L_out.shape[0] < 1:
        raise ValueError(f"L must be a non-empty square 2D matrix, got {L_out.shape}.")
    M = L_out.shape[0]
    if x.ndim != 1 or x.shape[0] != M:
        raise ValueError(f"u must be a 1D vector of length {M}, got {x.shape}.")

    for k in range(M):
        l_kk = float(L_out[k, k])
        if l_kk <= 0.0:
            raise ValueError(f"Non-positive Cholesky diagonal L[{k}, {k}] = {l_kk}.")
        # Use math.hypot to prevent overflow when squaring l_kk and x[k]
        r = math.hypot(l_kk, float(x[k]))
        c = r / l_kk
        s = float(x[k]) / l_kk
        L_out[k, k] = r
        if k + 1 < M:
            # Gill-Golub-Murray-Saunders / Seeger recurrence: updated x uses updated L_out
            L_out[k + 1 :, k] = (L_out[k + 1 :, k] + s * x[k + 1 :]) / c
            x[k + 1 :] = c * x[k + 1 :] - s * L_out[k + 1 :, k]
    return L_out


def cholesky_rank1_downdate(L: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Compute rank-1 Cholesky downdate: L_new @ L_new.T = L @ L.T - u @ u.T in O(M^2).

    Input:
        L (np.ndarray): Lower-triangular Cholesky factor of shape (M, M), float64, diag > 0.
        u (np.ndarray): Rank-1 downdate vector of shape (M,), float64.

    Output:
        np.ndarray: New lower-triangular Cholesky factor of shape (M, M), float64.

    Raises:
        ValueError: If shapes are invalid, diagonal <= 0, or matrix loses positive
            definiteness (L[k, k]^2 - x[k]^2 <= 1e-12).
    """
    # Copy before looping so input L is never left partially mutated if an error is raised
    L_out = np.array(L, dtype=np.float64, copy=True)
    x = np.array(u, dtype=np.float64, copy=True)
    if L_out.ndim != 2 or L_out.shape[0] != L_out.shape[1] or L_out.shape[0] < 1:
        raise ValueError(f"L must be a non-empty square 2D matrix, got {L_out.shape}.")
    M = L_out.shape[0]
    if x.ndim != 1 or x.shape[0] != M:
        raise ValueError(f"u must be a 1D vector of length {M}, got {x.shape}.")

    for k in range(M):
        l_kk = float(L_out[k, k])
        xk = float(x[k])
        diff = l_kk * l_kk - xk * xk
        if l_kk <= 0.0 or diff <= _CHOLESKY_DOWNDATE_EPS:
            raise ValueError(
                "Cholesky downdate failed: matrix lost positive definiteness."
            )
        r = math.sqrt(diff)
        c = r / l_kk
        s = xk / l_kk
        L_out[k, k] = r
        if k + 1 < M:
            L_out[k + 1 :, k] = (L_out[k + 1 :, k] - s * x[k + 1 :]) / c
            x[k + 1 :] = c * x[k + 1 :] - s * L_out[k + 1 :, k]
    return L_out


def log_multivariate_t(
    v: np.ndarray,
    mu_k: np.ndarray,
    L_psi: np.ndarray,
    kappa_k: float,
    nu_k: float,
) -> float:
    """Evaluate the posterior predictive log Multivariate Student-t density (Eq. 1 & 2) in O(M^2).

    Operates directly on the lower-triangular Cholesky factor L_psi of Psi_k without
    copying or scaling L_psi.

    Input:
        v (np.ndarray): Word embedding vector of shape (M,), float64.
        mu_k (np.ndarray): Posterior mean of topic k of shape (M,), float64.
        L_psi (np.ndarray): Lower-triangular Cholesky factor of Psi_k of shape (M, M), float64.
        kappa_k (float): Posterior mean precision parameter (> 0).
        nu_k (float): Posterior Inverse-Wishart degrees of freedom (> M - 1).

    Output:
        float: Log density log t_{nu_k - M + 1}(v | mu_k, c_k * Psi_k).

    Raises:
        ValueError: If kappa_k <= 0 or nu_k <= M - 1.
    """
    M = v.shape[0]
    df = float(nu_k) - float(M) + 1.0
    if kappa_k <= 0.0:
        raise ValueError(f"kappa_k must be > 0, got {kappa_k}.")
    if df <= 0.0:
        raise ValueError(f"nu_k must satisfy nu_k > M - 1 (M={M}), got {nu_k}.")

    c_k = (float(kappa_k) + 1.0) / (float(kappa_k) * df)
    # Compute log|Sigma'| = M * log(c_k) + 2 * sum(log(diag(L_psi))) in O(M)
    log_det_sigma = float(M) * math.log(c_k) + 2.0 * float(
        np.sum(np.log(np.diagonal(L_psi)))
    )
    # Solve lower-triangular system directly on L_psi without copying or scaling
    x = solve_triangular(L_psi, v - mu_k, lower=True, check_finite=False)
    quad = float(np.dot(x, x)) / c_k
    # Always use floating-point 0.5 multiplier to avoid integer division bugs for odd M
    return float(
        gammaln(0.5 * (df + M))
        - gammaln(0.5 * df)
        - 0.5 * M * math.log(df * math.pi)
        - 0.5 * log_det_sigma
        - 0.5 * (df + M) * math.log1p(quad / df)
    )


def log_multivariate_t_batch(
    V: np.ndarray,
    mu_k: np.ndarray,
    L_psi: np.ndarray,
    kappa_k: float,
    nu_k: float,
) -> np.ndarray:
    """Vectorized log Multivariate Student-t evaluation for B vectors via a single LAPACK dtrsm call.

    Input:
        V (np.ndarray): Matrix of embedding vectors of shape (B, M), float64 (B >= 0).
        mu_k (np.ndarray): Posterior mean of topic k of shape (M,), float64.
        L_psi (np.ndarray): Lower-triangular Cholesky factor of Psi_k of shape (M, M), float64.
        kappa_k (float): Posterior mean precision parameter (> 0).
        nu_k (float): Posterior Inverse-Wishart degrees of freedom (> M - 1).

    Output:
        np.ndarray: 1D float64 array of shape (B,) containing log-densities for each row of V.

    Raises:
        ValueError: If kappa_k <= 0 or nu_k <= M - 1.
    """
    if V.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)

    M = V.shape[1]
    df = float(nu_k) - float(M) + 1.0
    if kappa_k <= 0.0:
        raise ValueError(f"kappa_k must be > 0, got {kappa_k}.")
    if df <= 0.0:
        raise ValueError(f"nu_k must satisfy nu_k > M - 1 (M={M}), got {nu_k}.")

    c_k = (float(kappa_k) + 1.0) / (float(kappa_k) * df)
    log_det_sigma = float(M) * math.log(c_k) + 2.0 * float(
        np.sum(np.log(np.diagonal(L_psi)))
    )
    const_term = float(
        gammaln(0.5 * (df + M))
        - gammaln(0.5 * df)
        - 0.5 * M * math.log(df * math.pi)
        - 0.5 * log_det_sigma
    )
    # Solve all B right-hand sides simultaneously in a single triangular solve (BLAS dtrsm)
    X = solve_triangular(L_psi, (V - mu_k).T, lower=True, check_finite=False)
    quad = np.einsum("ij,ij->j", X, X) / c_k
    return const_term - 0.5 * (df + M) * np.log1p(quad / df)


# ======================================================================
# Layer 2: Vose's Alias Table (O(K) build, O(1) sample)
# ======================================================================


class AliasTable:
    """Vose's Alias Method for O(1) discrete sampling with an amortized sample queue.

    Stores both the ``prob``/``alias`` tables and the unshifted stale log-proposal
    values (``log_q_stale``, ``log_Q``) so the language-model branch shares the exact
    same scale as the document branch in Metropolis-Hastings acceptance ratios.
    """

    def __init__(
        self,
        weights: Optional[ArrayLike] = None,
        *,
        is_log: bool = False,
        queue_capacity: Optional[int] = None,
    ) -> None:
        """Initialize an empty Vose AliasTable or build immediately from weights.

        Input:
            weights (Optional[ArrayLike]): Positive weights or log-weights of shape (K,).
            is_log (bool): True if weights are unnormalized log-probabilities.
            queue_capacity (Optional[int]): Pre-drawn sample queue capacity (defaults to K).

        Output:
            None.
        """
        if queue_capacity is not None and queue_capacity < 1:
            raise ValueError(f"queue_capacity must be >= 1, got {queue_capacity}.")
        self.K: int = 0
        self.prob: np.ndarray = np.empty((0,), dtype=np.float64)
        self.alias: np.ndarray = np.empty((0,), dtype=np.int64)
        self.log_q_stale: np.ndarray = np.empty((0,), dtype=np.float64)
        self.log_Q: float = -math.inf
        self._queue_capacity: Optional[int] = queue_capacity
        self._queue: np.ndarray = np.empty((0,), dtype=np.int64)
        self._cursor: int = 0

        if weights is not None:
            self.build(weights, is_log=is_log)

    def build(
        self,
        weights: ArrayLike,
        *,
        is_log: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> AliasTable:
        """Build the prob and alias tables in O(K) using Vose's linear-time algorithm.

        Input:
            weights (ArrayLike): 1D weight array of shape (K,), K >= 1.
            is_log (bool): True if weights are unnormalized log-weights.
            rng (Optional[np.random.Generator]): If provided, pre-fill the sample queue.

        Output:
            AliasTable: Built ``self`` instance.

        Raises:
            ValueError: If weights are empty, not 1D, non-finite, negative, or sum to <= 0.
        """
        raw = weights.detach().cpu().numpy() if isinstance(weights, torch.Tensor) else weights
        w_arr = np.ascontiguousarray(raw, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] < 1:
            raise ValueError(
                f"weights must be a non-empty 1D array, got shape {w_arr.shape}."
            )
        K = int(w_arr.shape[0])

        if is_log:
            if np.any(np.isnan(w_arr)) or np.any(np.isposinf(w_arr)):
                raise ValueError("log weights contain NaN or +Inf.")
            if not np.any(np.isfinite(w_arr)):
                raise ValueError("log weights must contain at least one finite entry.")
            # Preserve exact unshifted log_q_stale and log_Q for MH acceptance ratios
            self.log_q_stale = w_arr.copy()
            self.log_Q = float(logsumexp(self.log_q_stale))
            p = np.exp(self.log_q_stale - self.log_Q)
        else:
            if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
                raise ValueError("weights must be finite and non-negative.")
            total = float(np.sum(w_arr))
            if total <= 0.0:
                raise ValueError("Sum of weights must be strictly positive.")
            p = w_arr / total
            self.log_Q = math.log(total)
            with np.errstate(divide="ignore"):
                self.log_q_stale = np.where(w_arr > 0.0, np.log(w_arr), -math.inf)

        prob = np.zeros(K, dtype=np.float64)
        alias = np.zeros(K, dtype=np.int64)
        scaled = p * float(K)

        small: List[int] = []
        large: List[int] = []
        for idx in range(K):
            if scaled[idx] < 1.0:
                small.append(idx)
            else:
                large.append(idx)

        while small and large:
            l_idx = small.pop()
            g_idx = large.pop()
            prob[l_idx] = scaled[l_idx]
            alias[l_idx] = g_idx
            # Parenthesize (scaled[g] + scaled[l]) - 1.0 for better floating-point stability
            scaled[g_idx] = (scaled[g_idx] + scaled[l_idx]) - 1.0
            if scaled[g_idx] < 1.0:
                small.append(g_idx)
            else:
                large.append(g_idx)

        # Remaining indices due to rounding around 1.0 receive exact probability 1.0
        for idx in large:
            prob[idx] = 1.0
            alias[idx] = idx
        for idx in small:
            prob[idx] = 1.0
            alias[idx] = idx

        self.K = K
        self.prob = prob
        self.alias = alias

        if rng is not None:
            self.refill_queue(rng)
        else:
            self._queue = np.empty((0,), dtype=np.int64)
            self._cursor = 0
        return self

    def sample(self, rng: np.random.Generator) -> int:
        """Draw a single discrete sample directly from the alias table in O(1).

        Input:
            rng (np.random.Generator): Random number generator.

        Output:
            int: Sampled topic index in [0, K - 1].

        Raises:
            RuntimeError: If the table has not been built yet.
        """
        if self.K < 1:
            raise RuntimeError("AliasTable has not been built yet.")
        col = int(rng.integers(0, self.K))
        if float(rng.random()) < float(self.prob[col]):
            return col
        return int(self.alias[col])

    def sample_many(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw `size` independent samples vectorized from the alias table.

        Input:
            size (int): Number of samples to draw (>= 0).
            rng (np.random.Generator): Random number generator.

        Output:
            np.ndarray: 1D int64 array of shape (size,) with indices in [0, K - 1].

        Raises:
            RuntimeError: If the table has not been built yet.
            ValueError: If size < 0.
        """
        if self.K < 1:
            raise RuntimeError("AliasTable has not been built yet.")
        if size < 0:
            raise ValueError(f"size must be >= 0, got {size}.")
        if size == 0:
            return np.empty((0,), dtype=np.int64)
        cols = rng.integers(0, self.K, size=size)
        u = rng.random(size=size)
        return np.where(u < self.prob[cols], cols, self.alias[cols]).astype(
            np.int64, copy=False
        )

    def refill_queue(self, rng: np.random.Generator) -> None:
        """Refill the pre-drawn sample queue with `queue_capacity` (default K) samples.

        Input:
            rng (np.random.Generator): Random number generator.

        Output:
            None.
        """
        cap = self._queue_capacity if self._queue_capacity is not None else self.K
        self._queue = self.sample_many(cap, rng)
        self._cursor = 0

    @property
    def remaining(self) -> int:
        """Return the number of unused pre-drawn samples left in the queue.

        Output:
            int: Available sample count (>= 0).
        """
        return int(self._queue.shape[0] - self._cursor)

    def draw_queued(self) -> int:
        """Pop one pre-drawn sample from the queue in O(1) without calling the RNG.

        Output:
            int: Topic index in [0, K - 1].

        Raises:
            RuntimeError: If the sample queue is exhausted.
        """
        if self._cursor >= self._queue.shape[0]:
            raise RuntimeError("AliasTable sample queue is exhausted.")
        val = int(self._queue[self._cursor])
        self._cursor += 1
        return val


# ======================================================================
# Layer 3: Posterior NIW Sufficient Statistics (TopicState)
# ======================================================================


class TopicState:
    """Manages NIW sufficient statistics and posterior parameters for K topics in Gaussian LDA.

    Maintains the lower-triangular Cholesky factor ``L_psi[k]`` of the posterior scale
    matrix ``Psi_k`` (such that ``L_psi[k] @ L_psi[k].T == Psi_k``) alongside ``N_k``,
    ``sum_v``, ``sum_vvT``, ``mu_k``, ``kappa_k``, and ``nu_k``.
    """

    def __init__(
        self,
        n_topics: int,
        dim: int,
        *,
        kappa0: float = 0.1,
        nu0: Optional[float] = None,
        mu0: Optional[ArrayLike] = None,
        Psi0: Optional[ArrayLike] = None,
        psi_scale: float = 3.0,
    ) -> None:
        """Initialize the NIW prior and allocate posterior buffers for K topics.

        Input:
            n_topics (int): Total number of topics K >= 1.
            dim (int): Embedding dimension M >= 1.
            kappa0 (float): Prior mean precision parameter (> 0, default 0.1).
            nu0 (Optional[float]): Prior degrees of freedom (> M - 1, default M + 2).
            mu0 (Optional[ArrayLike]): Prior mean vector of shape (M,) (default zeros).
            Psi0 (Optional[ArrayLike]): Prior SPD scale matrix of shape (M, M).
            psi_scale (float): Scalar multiplier for Psi0 = psi_scale * I when Psi0 is None (> 0).

        Output:
            None.

        Raises:
            ValueError: If any hyperparameter is invalid or Psi0 is not symmetric positive definite.
        """
        if n_topics < 1:
            raise ValueError(f"n_topics must be >= 1, got {n_topics}.")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        if kappa0 <= 0.0:
            raise ValueError(f"kappa0 must be > 0, got {kappa0}.")

        nu_val = float(dim + 2) if nu0 is None else float(nu0)
        if nu_val <= float(dim - 1):
            raise ValueError(
                f"nu0 must satisfy nu0 > M - 1 (M={dim}), got {nu_val}."
            )

        if mu0 is None:
            mu0_arr = np.zeros(dim, dtype=np.float64)
        else:
            mu0_arr = _to_float64_1d(mu0, expected_dim=dim, name="mu0").copy()

        if Psi0 is None:
            if psi_scale <= 0.0:
                raise ValueError(f"psi_scale must be > 0, got {psi_scale}.")
            psi0_arr = float(psi_scale) * np.eye(dim, dtype=np.float64)
        else:
            psi0_arr = _to_float64_2d(Psi0, name="Psi0")
            if psi0_arr.shape != (dim, dim):
                raise ValueError(
                    f"Psi0 must have shape ({dim}, {dim}), got {psi0_arr.shape}."
                )
            if not np.allclose(psi0_arr, psi0_arr.T, atol=1e-10):
                raise ValueError("Psi0 must be symmetric.")
            psi0_arr = 0.5 * (psi0_arr + psi0_arr.T)

        try:
            l_psi0 = np.linalg.cholesky(psi0_arr)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Psi0 must be symmetric positive definite.") from exc

        self.K: int = int(n_topics)
        self.M: int = int(dim)
        self.kappa0: float = float(kappa0)
        self.nu0: float = nu_val
        self.mu0: np.ndarray = mu0_arr
        self.Psi0: np.ndarray = psi0_arr
        self.L_psi0: np.ndarray = l_psi0

        # Precompute prior constants for Eq. (2) and Eq. (3)
        self._kappa0_mu0: np.ndarray = self.kappa0 * self.mu0
        self._prior_outer: np.ndarray = self.kappa0 * np.outer(self.mu0, self.mu0)

        # Sufficient statistics and posterior parameters for all K topics
        self.N_k: np.ndarray = np.zeros(self.K, dtype=np.int64)
        self.sum_v: np.ndarray = np.zeros((self.K, self.M), dtype=np.float64)
        self.sum_vvT: np.ndarray = np.zeros((self.K, self.M, self.M), dtype=np.float64)
        self.kappa_k: np.ndarray = np.full(self.K, self.kappa0, dtype=np.float64)
        self.nu_k: np.ndarray = np.full(self.K, self.nu0, dtype=np.float64)
        self.mu_k: np.ndarray = np.tile(self.mu0, (self.K, 1))
        self.L_psi: np.ndarray = np.tile(self.L_psi0, (self.K, 1, 1))

    def reset_from_assignments(
        self,
        embeddings: np.ndarray,
        docs_word_ids: Sequence[np.ndarray],
        assignments: Sequence[np.ndarray],
    ) -> None:
        """Aggregate all sufficient statistics from initial assignments using BLAS matrix ops.

        Input:
            embeddings (np.ndarray): Vocabulary embedding table of shape (V, M), float64.
            docs_word_ids (Sequence[np.ndarray]): List of 1D word ID arrays per document.
            assignments (Sequence[np.ndarray]): Corresponding initial topic assignment arrays.

        Output:
            None (updates all statistics and Cholesky factors in-place).
        """
        self.N_k.fill(0)
        self.sum_v.fill(0.0)
        self.sum_vvT.fill(0.0)

        non_empty_words = [doc for doc in docs_word_ids if doc.size > 0]
        non_empty_z = [z for z in assignments if z.size > 0]
        if non_empty_words:
            all_words = np.concatenate(non_empty_words)
            all_z = np.concatenate(non_empty_z)
            for k in range(self.K):
                mask = all_z == k
                count = int(np.count_nonzero(mask))
                if count > 0:
                    V_k = embeddings[all_words[mask]]
                    self.N_k[k] = count
                    self.sum_v[k] = V_k.sum(axis=0)
                    # Leverage BLAS GEMM instead of per-token outer-product accumulation
                    self.sum_vvT[k] = V_k.T @ V_k

        self.kappa_k = self.kappa0 + self.N_k.astype(np.float64)
        self.nu_k = self.nu0 + self.N_k.astype(np.float64)
        self.mu_k = (self._kappa0_mu0[None, :] + self.sum_v) / self.kappa_k[:, None]
        self.recompute_cholesky()

    def add_vector(self, k: int, v: np.ndarray) -> None:
        """Add a word vector to topic k and apply an O(M^2) rank-1 Cholesky update.

        Required ordering (Eq. 4): update N_k, sum_v, sum_vvT, kappa_k, and mu_k FIRST,
        then compute u and apply cholesky_rank1_update.

        Input:
            k (int): Topic index (0 <= k < K).
            v (np.ndarray): Word embedding vector of shape (M,), float64.

        Output:
            None (mutates topic k in-place).
        """
        self.N_k[k] += 1
        self.sum_v[k] += v
        self.sum_vvT[k] += np.outer(v, v)

        # Compute directly from N_k to avoid scalar drift accumulation
        kappa_new = self.kappa0 + float(self.N_k[k])
        nu_new = self.nu0 + float(self.N_k[k])
        self.kappa_k[k] = kappa_new
        self.nu_k[k] = nu_new
        self.mu_k[k] = (self._kappa0_mu0 + self.sum_v[k]) / kappa_new

        # Rank-1 Cholesky update runs AFTER updating kappa_k and mu_k
        scale = math.sqrt(kappa_new / (kappa_new - 1.0))
        u = scale * (self.mu_k[k] - v)
        self.L_psi[k] = cholesky_rank1_update(self.L_psi[k], u)

    def remove_vector(self, k: int, v: np.ndarray) -> None:
        """Remove a word vector from topic k and apply an O(M^2) rank-1 Cholesky downdate.

        Required ordering (Footnote 2): run cholesky_rank1_downdate BEFORE decrementing
        kappa_k and mu_k; if the downdate fails numerically, fallback recomputation from
        Eq. (3) runs AFTER subtracting v's statistics so L_psi[k] reflects the new state.

        Input:
            k (int): Topic index with N_k[k] >= 1.
            v (np.ndarray): Word embedding vector to remove of shape (M,), float64.

        Output:
            None (mutates topic k in-place).

        Raises:
            ValueError: If N_k[k] <= 0.
        """
        if self.N_k[k] <= 0:
            raise ValueError(f"Cannot remove vector from empty topic {k}.")

        # Step 1: Compute u and attempt Cholesky downdate BEFORE decrementing kappa_k, mu_k
        kappa_cur = float(self.kappa_k[k])
        scale = math.sqrt(kappa_cur / (kappa_cur - 1.0))
        u = scale * (self.mu_k[k] - v)

        downdate_failed = False
        L_down: Optional[np.ndarray] = None
        try:
            L_down = cholesky_rank1_downdate(self.L_psi[k], u)
        except ValueError:
            downdate_failed = True

        # Step 2: Decrement sufficient statistics
        self.N_k[k] -= 1
        if self.N_k[k] == 0:
            # Zero out exact accumulators when topic becomes empty to remove float residue
            self.sum_v[k].fill(0.0)
            self.sum_vvT[k].fill(0.0)
        else:
            self.sum_v[k] -= v
            self.sum_vvT[k] -= np.outer(v, v)

        kappa_new = self.kappa0 + float(self.N_k[k])
        nu_new = self.nu0 + float(self.N_k[k])
        self.kappa_k[k] = kappa_new
        self.nu_k[k] = nu_new
        self.mu_k[k] = (self._kappa0_mu0 + self.sum_v[k]) / kappa_new

        # Step 3: Fallback Cholesky recomputation from Eq. (3) AFTER removing v's statistics
        if downdate_failed or self.N_k[k] == 0:
            self.recompute_cholesky(k)
        else:
            assert L_down is not None
            self.L_psi[k] = L_down

    def compute_psi(self, k: int) -> np.ndarray:
        """Compute posterior scale matrix Psi_k directly from sufficient statistics (Eq. 3).

        Input:
            k (int): Topic index (0 <= k < K).

        Output:
            np.ndarray: Symmetric positive definite matrix Psi_k of shape (M, M), float64.
        """
        if self.N_k[k] == 0:
            return self.Psi0.copy()
        psi = (
            self.Psi0
            + self.sum_vvT[k]
            + self._prior_outer
            - float(self.kappa_k[k]) * np.outer(self.mu_k[k], self.mu_k[k])
        )
        return 0.5 * (psi + psi.T)

    def recompute_cholesky(self, k: Optional[int] = None) -> None:
        """Recompute Cholesky factors L_psi from Eq. (3) to eliminate accumulated numerical drift.

        Input:
            k (Optional[int]): Specific topic index to refresh, or None for all K topics.

        Output:
            None (updates self.L_psi in-place).
        """
        targets = range(self.K) if k is None else (int(k),)
        eye: Optional[np.ndarray] = None
        for idx in targets:
            if self.N_k[idx] == 0:
                self.mu_k[idx] = self.mu0.copy()
                self.L_psi[idx] = self.L_psi0.copy()
                continue

            psi = self.compute_psi(idx)
            try:
                self.L_psi[idx] = np.linalg.cholesky(psi)
            except np.linalg.LinAlgError:
                # Safety net: escalate tiny diagonal jitter under extreme cancellation
                if eye is None:
                    eye = np.eye(self.M, dtype=np.float64)
                jitter = 1e-12
                solved = False
                for _ in range(6):
                    try:
                        self.L_psi[idx] = np.linalg.cholesky(psi + jitter * eye)
                        solved = True
                        break
                    except np.linalg.LinAlgError:
                        jitter *= 10.0
                if not solved:
                    raise

    def posterior_covariance(self, k: int) -> np.ndarray:
        """Return estimated posterior covariance Sigma_k = Psi_k / (nu_k - M + 1) (Eq. 2).

        Input:
            k (int): Topic index (0 <= k < K).

        Output:
            np.ndarray: Posterior covariance matrix of shape (M, M), float64.
        """
        psi_k = self.L_psi[k] @ self.L_psi[k].T
        psi_k = 0.5 * (psi_k + psi_k.T)
        return psi_k / (float(self.nu_k[k]) - float(self.M) + 1.0)


# ======================================================================
# Layer 4: GaussianLDA Model (GibbsClusterer & ClustererFactory)
# ======================================================================


@ClustererFactory.register("gaussian_lda", "glda")
class GaussianLDA(GibbsClusterer):
    """Gaussian LDA (Das, Zaheer & Dyer, ACL-IJCNLP 2015) integrated with GibbsClusterer.

    Supports both Collapsed Gibbs samplers (``"cholesky"`` and ``"alias_cholesky"``),
    ``np.ndarray`` and ``torch.Tensor`` inputs, fixed-parameter held-out inference
    ``infer_document()`` for OOV words, and online mini-batch learning ``partial_fit()``.
    """

    def __init__(
        self,
        n_topics: int = 10,
        embeddings: Optional[ArrayLike] = None,
        *,
        alpha: Optional[Union[float, ArrayLike]] = None,
        kappa: float = 0.1,
        nu: Optional[float] = None,
        mu0: Optional[Union[Literal["zero", "mean"], ArrayLike]] = "zero",
        psi_scale: float = 3.0,
        Psi0: Optional[ArrayLike] = None,
        sampler: Literal["cholesky", "alias_cholesky"] = "alias_cholesky",
        mh_steps: int = 2,
        recompute_every: int = 10,
        seed: Optional[int] = 42,
        event_bus: Optional[ClusterEventBus] = None,
    ) -> None:
        """Initialize the Gaussian LDA model and validate all hyperparameters.

        Input:
            n_topics (int): Total number of topics K >= 1 (default 10).
            embeddings (Optional[ArrayLike]): Frozen embedding table of shape (V, M).
            alpha (Optional[Union[float, ArrayLike]]): Positive Dirichlet prior (default 1/K).
            kappa (float): NIW mean precision prior (> 0, default 0.1).
            nu (Optional[float]): NIW degrees of freedom (> M - 1, default M + 2).
            mu0 (Optional[Union[Literal["zero", "mean"], ArrayLike]]): Prior mean mode or vector.
            psi_scale (float): Scale multiplier for Psi0 = psi_scale * I (> 0, default 3.0).
            Psi0 (Optional[ArrayLike]): Custom SPD prior scale matrix of shape (M, M).
            sampler (Literal["cholesky", "alias_cholesky"]): Collapsed Gibbs sampling mode.
            mh_steps (int): Metropolis-Hastings steps per token (>= 1, default 2).
            recompute_every (int): Interval in sweeps to recompute Cholesky factors (>= 0, default 10).
            seed (Optional[int]): Random seed for np.random.default_rng.
            event_bus (Optional[ClusterEventBus]): Event bus for observing Gibbs iterations.

        Output:
            None.

        Raises:
            ValueError: If any hyperparameter is out of its valid domain.
        """
        super().__init__(event_bus=event_bus)

        if n_topics < 1:
            raise ValueError(f"n_topics must be >= 1, got {n_topics}.")
        if kappa <= 0.0:
            raise ValueError(f"kappa must be > 0, got {kappa}.")
        if psi_scale <= 0.0:
            raise ValueError(f"psi_scale must be > 0, got {psi_scale}.")
        if sampler not in ("cholesky", "alias_cholesky"):
            raise ValueError(
                f"sampler must be 'cholesky' or 'alias_cholesky', got {sampler!r}."
            )
        if mh_steps < 1:
            raise ValueError(f"mh_steps must be >= 1, got {mh_steps}.")
        if recompute_every < 0:
            raise ValueError(f"recompute_every must be >= 0, got {recompute_every}.")

        self.n_topics: int = int(n_topics)
        self.kappa: float = float(kappa)
        self.nu: Optional[float] = None if nu is None else float(nu)
        self.mu0_spec: Optional[Union[Literal["zero", "mean"], ArrayLike]] = mu0
        self.psi_scale: float = float(psi_scale)
        self._Psi0_init: Optional[np.ndarray] = (
            None if Psi0 is None else _to_float64_2d(Psi0, name="Psi0")
        )
        self.sampler: Literal["cholesky", "alias_cholesky"] = sampler
        self.mh_steps: int = int(mh_steps)
        self.recompute_every: int = int(recompute_every)
        self.seed: Optional[int] = seed

        # Normalize Dirichlet prior to a (K,) vector to support symmetric and asymmetric priors
        if alpha is None:
            alpha_vec = np.full(self.n_topics, 1.0 / float(self.n_topics), dtype=np.float64)
        elif isinstance(alpha, (int, float, np.floating, np.integer)):
            alpha_scalar = float(alpha)
            if not math.isfinite(alpha_scalar) or alpha_scalar <= 0.0:
                raise ValueError(f"alpha must be > 0, got {alpha}.")
            alpha_vec = np.full(self.n_topics, alpha_scalar, dtype=np.float64)
        else:
            alpha_vec = _to_float64_1d(alpha, expected_dim=self.n_topics, name="alpha")
            if np.any(alpha_vec <= 0.0):
                raise ValueError("All elements of alpha must be strictly positive.")

        self.alpha_vec: np.ndarray = alpha_vec
        self.alpha_sum: float = float(np.sum(alpha_vec))
        self._log_alpha: np.ndarray = np.log(alpha_vec)

        self.rng: np.random.Generator = np.random.default_rng(seed)

        # Validate and store embeddings if provided at initialization
        self.embeddings: Optional[np.ndarray] = None
        self._dim: Optional[int] = None
        if embeddings is not None:
            emb = _to_float64_2d(embeddings, name="embeddings")
            self.embeddings = emb.copy()
            self._dim = int(emb.shape[1])
            if self.nu is not None and self.nu <= float(self._dim - 1):
                raise ValueError(
                    f"nu must satisfy nu > M - 1 (M={self._dim}), got {self.nu}."
                )
            if self._Psi0_init is not None and self._Psi0_init.shape != (
                self._dim,
                self._dim,
            ):
                raise ValueError(
                    f"Psi0 shape {self._Psi0_init.shape} does not match embedding dim {self._dim}."
                )

        # Fitted state
        self.topic_state: Optional[TopicState] = None
        self.is_fitted_: bool = False
        self.log_likelihood_history_: List[float] = []
        self.last_batch_theta_: Optional[np.ndarray] = None
        self.last_batch_assignments_: Optional[List[np.ndarray]] = None

        self._docs_word_ids: List[np.ndarray] = []
        self._assignments: List[np.ndarray] = []
        self._n_kd: np.ndarray = np.empty((0, self.n_topics), dtype=np.int64)
        self._active_ks: np.ndarray = np.empty((0, self.n_topics), dtype=np.int64)
        self._active_pos: np.ndarray = np.empty((0, self.n_topics), dtype=np.int64)
        self._active_len: np.ndarray = np.empty((0,), dtype=np.int64)
        self._alias_tables: List[Optional[AliasTable]] = []
        self._n_iters_run: int = 0
        self._total_tokens: int = 0

        # Timestamped per-token log_t cache (O(1) clear per token)
        self._token_stamp: int = 0
        self._log_t_val_arr: np.ndarray = np.zeros(self.n_topics, dtype=np.float64)
        self._log_t_stamp_arr: np.ndarray = np.zeros(self.n_topics, dtype=np.int64)

    @property
    def K(self) -> int:
        """Return total number of topics K.

        Output:
            int: Number of topics K.
        """
        return self.n_topics

    @property
    def dim(self) -> Optional[int]:
        """Return embedding dimensionality M (or None if not yet inferred).

        Output:
            Optional[int]: Embedding dimension M.
        """
        return self._dim

    @property
    def vocab_size(self) -> int:
        """Return current vocabulary size V in the embedding table.

        Output:
            int: Vocabulary size V (0 if embeddings are not initialized).
        """
        return 0 if self.embeddings is None else int(self.embeddings.shape[0])

    @property
    def assignments(self) -> List[np.ndarray]:
        """Return a copy of token-level topic assignments across all retained documents.

        Output:
            List[np.ndarray]: List of 1D int64 topic assignment arrays.
        """
        return self._extract_assignments()

    def _prepare_corpus(
        self,
        data: Any,
        *,
        embeddings: Optional[ArrayLike] = None,
        new_embeddings: Optional[ArrayLike] = None,
        allow_vocab_init: bool = True,
    ) -> List[np.ndarray]:
        """Normalize heterogeneous document inputs into a list of 1D int64 word ID arrays.

        Supports two input formats:
        1. ``docs_word_ids``: sequence of 1D integer arrays paired with ``embeddings`` (V, M).
        2. ``docs_vecs``: sequence of 2D matrices (N_d, M) (auto-builds/appends embeddings).

        Input:
            data (Any): Collection of documents (1D word IDs or 2D embedding matrices).
            embeddings (Optional[ArrayLike]): Initial vocabulary table (V, M).
            new_embeddings (Optional[ArrayLike]): New OOV word vectors to append during online updates.
            allow_vocab_init (bool): Allow replacing self.embeddings when called from fit().

        Output:
            List[np.ndarray]: List of 1D int64 word ID arrays in [0, V - 1].

        Raises:
            ValueError: If corpus is empty, embeddings are missing, dimensions mismatch, or IDs are out of bounds.
        """
        if allow_vocab_init and embeddings is not None:
            emb = _to_float64_2d(embeddings, name="embeddings")
            self.embeddings = emb.copy()
            self._dim = int(emb.shape[1])

        if new_embeddings is not None:
            new_emb = _to_float64_2d(new_embeddings, name="new_embeddings")
            if self.embeddings is None:
                self.embeddings = new_emb.copy()
                self._dim = int(new_emb.shape[1])
            else:
                if int(new_emb.shape[1]) != self._dim:
                    raise ValueError(
                        f"new_embeddings dim {new_emb.shape[1]} != model dim {self._dim}."
                    )
                self.embeddings = np.ascontiguousarray(
                    np.vstack([self.embeddings, new_emb]), dtype=np.float64
                )
                self._alias_tables.extend([None] * int(new_emb.shape[0]))

        raw_docs = list(data)
        if not raw_docs:
            raise ValueError("Input document collection must not be empty.")

        # Detect whether documents are passed as 2D vector matrices or 1D word ID sequences
        is_vector_docs = False
        for item in raw_docs:
            probe = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)
            if probe.ndim == 2:
                is_vector_docs = True
                break
            if probe.ndim == 1:
                is_vector_docs = False
                break
            raise ValueError(
                f"Each document must be 1D word_ids or 2D vector matrix, got ndim={probe.ndim}."
            )

        if is_vector_docs:
            doc_mats: List[np.ndarray] = []
            inferred_dim = self._dim
            for item in raw_docs:
                mat = _to_float64_2d(item, name="doc_vecs", allow_empty_rows=True)
                if inferred_dim is None:
                    inferred_dim = int(mat.shape[1])
                elif int(mat.shape[1]) != inferred_dim:
                    raise ValueError(
                        f"Inconsistent vector dim in document: got {mat.shape[1]}, expected {inferred_dim}."
                    )
                doc_mats.append(mat)

            non_empty_mats = [m for m in doc_mats if m.shape[0] > 0]
            if not non_empty_mats:
                raise ValueError("All vector documents are empty.")
            stacked = np.ascontiguousarray(np.vstack(non_empty_mats), dtype=np.float64)

            if allow_vocab_init or self.embeddings is None:
                offset = 0
                self.embeddings = stacked
                self._dim = int(stacked.shape[1])
            else:
                offset = int(self.embeddings.shape[0])
                self.embeddings = np.ascontiguousarray(
                    np.vstack([self.embeddings, stacked]), dtype=np.float64
                )
                self._alias_tables.extend([None] * int(stacked.shape[0]))

            docs_ids: List[np.ndarray] = []
            cursor = offset
            for mat in doc_mats:
                n_tokens = int(mat.shape[0])
                docs_ids.append(np.arange(cursor, cursor + n_tokens, dtype=np.int64))
                cursor += n_tokens
            return docs_ids

        # 1D word ID branch requires an initialized embedding table
        if self.embeddings is None:
            raise ValueError(
                "embeddings must be provided when documents are passed as word IDs."
            )
        vocab_size = int(self.embeddings.shape[0])
        return [_to_word_ids_1d(item, vocab_size=vocab_size) for item in raw_docs]

    def _active_add(self, d: int, k: int) -> None:
        """Insert topic k into document d's active topic list in O(1).

        Input:
            d (int): Document index.
            k (int): Topic index transitioning from count 0 to 1.

        Output:
            None (updates _active_ks, _active_pos, and _active_len in-place).
        """
        if self._active_pos[d, k] == -1:
            idx = int(self._active_len[d])
            self._active_ks[d, idx] = k
            self._active_pos[d, k] = idx
            self._active_len[d] = idx + 1

    def _active_remove(self, d: int, k: int) -> None:
        """Remove topic k from document d's active topic list via O(1) swap-with-last.

        Input:
            d (int): Document index.
            k (int): Topic index whose count just reached 0.

        Output:
            None (updates _active_ks, _active_pos, and _active_len in-place).
        """
        pos = int(self._active_pos[d, k])
        if pos != -1:
            last_idx = int(self._active_len[d]) - 1
            last_k = int(self._active_ks[d, last_idx])
            self._active_ks[d, pos] = last_k
            self._active_pos[d, last_k] = pos
            self._active_pos[d, k] = -1
            self._active_len[d] = last_idx

    def _get_log_t_cached(self, k: int, v: np.ndarray) -> float:
        """Compute or fetch the cached log Student-t density for (v, k) on the current token.

        Input:
            k (int): Topic index (0 <= k < K).
            v (np.ndarray): Current token embedding vector of shape (M,), float64.

        Output:
            float: Current log_multivariate_t density for (v, k).
        """
        if self._log_t_stamp_arr[k] == self._token_stamp:
            return float(self._log_t_val_arr[k])
        assert self.topic_state is not None
        ts = self.topic_state
        val = log_multivariate_t(
            v,
            ts.mu_k[k],
            ts.L_psi[k],
            float(ts.kappa_k[k]),
            float(ts.nu_k[k]),
        )
        self._log_t_val_arr[k] = val
        self._log_t_stamp_arr[k] = self._token_stamp
        return val

    def _rebuild_alias_table(self, w: int) -> AliasTable:
        """Rebuild AliasTable for vocabulary word w from current topic parameters and refill queue.

        Input:
            w (int): Vocabulary word ID (0 <= w < V).

        Output:
            AliasTable: Updated alias table with pre-drawn samples for word w.
        """
        assert self.embeddings is not None
        v = self.embeddings[w]
        log_q = np.empty(self.n_topics, dtype=np.float64)
        for k in range(self.n_topics):
            # Populate the per-token cache so doc/MH evaluations on this token reuse it for free
            lt = self._get_log_t_cached(k, v)
            log_q[k] = float(self._log_alpha[k]) + lt

        table = self._alias_tables[w]
        if table is None:
            table = AliasTable(queue_capacity=max(self.n_topics, self.mh_steps))
            self._alias_tables[w] = table
        table.build(log_q, is_log=True, rng=self.rng)
        return table

    def _sample_token_cholesky(self, d: int, v: np.ndarray) -> int:
        """Sample a new topic for one token using the exact O(K * M^2) conditional distribution.

        Input:
            d (int): Document index (after decrementing n_kd[d, k_old]).
            v (np.ndarray): Word embedding vector (M,) (after removing from topic_state).

        Output:
            int: Sampled topic index k_new in [0, K - 1].
        """
        assert self.topic_state is not None
        ts = self.topic_state
        n_d = self._n_kd[d]
        log_p = np.empty(self.n_topics, dtype=np.float64)
        for k in range(self.n_topics):
            log_p[k] = math.log(float(n_d[k]) + float(self.alpha_vec[k])) + log_multivariate_t(
                v,
                ts.mu_k[k],
                ts.L_psi[k],
                float(ts.kappa_k[k]),
                float(ts.nu_k[k]),
            )
        log_norm = float(logsumexp(log_p))
        probs = np.exp(log_p - log_norm)
        u = float(self.rng.random())
        idx = int(np.searchsorted(np.cumsum(probs), u, side="right"))
        return min(idx, self.n_topics - 1)

    def _sample_token_alias_cholesky(
        self,
        d: int,
        w: int,
        v: np.ndarray,
        k_old: int,
    ) -> int:
        """Sample a new topic via the sparse K_d document branch + Alias Table + Metropolis-Hastings.

        Input:
            d (int): Document index (after decrementing n_kd[d, k_old]).
            w (int): Vocabulary word ID (0 <= w < V).
            v (np.ndarray): Word embedding vector (M,) (after removing from topic_state).
            k_old (int): Previous topic assignment (initial MH state to preserve detailed balance).

        Output:
            int: Sampled topic index k_new in [0, K - 1].
        """
        # O(1) cache invalidation for the new token via timestamp counter
        self._token_stamp += 1

        # Ensure sufficient queued samples BEFORE the MH loop so q_lm_stale stays invariant across all steps
        table = self._alias_tables[w]
        if table is None or table.remaining < self.mh_steps:
            table = self._rebuild_alias_table(w)

        k_d_len = int(self._active_len[d])
        n_d = self._n_kd[d]

        if k_d_len > 0:
            ks = self._active_ks[d, :k_d_len]
            log_p_doc = np.empty(k_d_len, dtype=np.float64)
            for idx in range(k_d_len):
                k = int(ks[idx])
                log_p_doc[idx] = math.log(float(n_d[k])) + self._get_log_t_cached(k, v)
            log_P_doc = float(logsumexp(log_p_doc))
            doc_cdf = np.cumsum(np.exp(log_p_doc - log_P_doc))
            # Mixture probability of selecting the document branch on the shared unshifted log scale
            prob_doc = math.exp(
                log_P_doc - float(np.logaddexp(log_P_doc, table.log_Q))
            )
        else:
            # Single-token document (K_d == 0 after removal): propose solely from the LM branch
            ks = self._active_ks[d, :0]
            doc_cdf = np.empty((0,), dtype=np.float64)
            prob_doc = 0.0

        log_q_stale = table.log_q_stale
        # Start the MH chain from the current state k_old to preserve exact MCMC detailed balance
        k_curr = int(k_old)

        for _ in range(self.mh_steps):
            if k_d_len > 0 and float(self.rng.random()) < prob_doc:
                pos = int(np.searchsorted(doc_cdf, float(self.rng.random()), side="right"))
                k_prop = int(ks[min(pos, k_d_len - 1)])
            else:
                k_prop = table.draw_queued()

            if k_prop == k_curr:
                continue

            lt_curr = self._get_log_t_cached(k_curr, v)
            lt_prop = self._get_log_t_cached(k_prop, v)

            n_curr = int(n_d[k_curr])
            n_prop = int(n_d[k_prop])

            log_pi_curr = math.log(float(n_curr) + float(self.alpha_vec[k_curr])) + lt_curr
            log_pi_prop = math.log(float(n_prop) + float(self.alpha_vec[k_prop])) + lt_prop

            if n_curr > 0:
                log_q_curr = float(
                    np.logaddexp(math.log(float(n_curr)) + lt_curr, log_q_stale[k_curr])
                )
            else:
                log_q_curr = float(log_q_stale[k_curr])

            if n_prop > 0:
                log_q_prop = float(
                    np.logaddexp(math.log(float(n_prop)) + lt_prop, log_q_stale[k_prop])
                )
            else:
                log_q_prop = float(log_q_stale[k_prop])

            log_accept = (log_pi_prop + log_q_curr) - (log_pi_curr + log_q_prop)
            # Guard against rng.random() == 0.0 to avoid ValueError in math.log(0.0)
            if log_accept >= 0.0:
                k_curr = k_prop
            else:
                u = float(self.rng.random())
                if u == 0.0 or math.log(u) < log_accept:
                    k_curr = k_prop

        return k_curr

    def _initialize_state(self, data: Any, **kwargs: Any) -> None:
        """Initialize corpus data, TopicState, random topic assignments, and sparse counts.

        Implements the abstract contract of ``GibbsClusterer``.

        Input:
            data (Any): Training documents (word ID sequences or 2D embedding matrices).
            **kwargs: Optional ``embeddings`` table of shape (V, M).

        Output:
            None.
        """
        docs = self._prepare_corpus(
            data,
            embeddings=kwargs.get("embeddings"),
            allow_vocab_init=True,
        )
        assert self.embeddings is not None and self._dim is not None
        M = self._dim

        # Resolve prior mean mu0 according to user configuration
        if self.mu0_spec is None or (
            isinstance(self.mu0_spec, str) and self.mu0_spec == "zero"
        ):
            mu0_arr = np.zeros(M, dtype=np.float64)
        elif isinstance(self.mu0_spec, str) and self.mu0_spec == "mean":
            mu0_arr = np.mean(self.embeddings, axis=0)
        elif isinstance(self.mu0_spec, str):
            raise ValueError(
                f"Unknown mu0 mode {self.mu0_spec!r}; expected 'zero', 'mean', or vector."
            )
        else:
            mu0_arr = _to_float64_1d(self.mu0_spec, expected_dim=M, name="mu0")

        self.topic_state = TopicState(
            n_topics=self.n_topics,
            dim=M,
            kappa0=self.kappa,
            nu0=self.nu,
            mu0=mu0_arr,
            Psi0=self._Psi0_init,
            psi_scale=self.psi_scale,
        )

        n_docs = len(docs)
        self._docs_word_ids = docs
        self._assignments = [
            self.rng.integers(0, self.n_topics, size=doc.shape[0], dtype=np.int64)
            for doc in docs
        ]
        self._n_kd = np.zeros((n_docs, self.n_topics), dtype=np.int64)
        self._active_ks = np.empty((n_docs, self.n_topics), dtype=np.int64)
        self._active_pos = np.full((n_docs, self.n_topics), -1, dtype=np.int64)
        self._active_len = np.zeros(n_docs, dtype=np.int64)

        total_tokens = 0
        for d, z_d in enumerate(self._assignments):
            total_tokens += int(z_d.shape[0])
            if z_d.size > 0:
                counts = np.bincount(z_d, minlength=self.n_topics)
                self._n_kd[d] = counts
                for k in range(self.n_topics):
                    if counts[k] > 0:
                        self._active_add(d, k)

        self.topic_state.reset_from_assignments(
            self.embeddings, self._docs_word_ids, self._assignments
        )
        self._alias_tables = [None] * int(self.embeddings.shape[0])
        self._n_iters_run = 0
        self._total_tokens = total_tokens
        self.is_fitted_ = True

    def _gibbs_step(
        self,
        data: Any = None,
        *,
        doc_indices: Optional[Sequence[int]] = None,
        **kwargs: Any,
    ) -> None:
        """Execute one Collapsed Gibbs sweep over the specified documents and periodically refresh Cholesky.

        Implements the abstract contract of ``GibbsClusterer``.

        Input:
            data (Any): Unused placeholder kept for GibbsClusterer signature compatibility.
            doc_indices (Optional[Sequence[int]]): Document indices to sweep (None sweeps all docs).

        Output:
            None.
        """
        assert self.topic_state is not None and self.embeddings is not None
        ts = self.topic_state
        embeddings = self.embeddings
        target_docs = (
            range(len(self._docs_word_ids)) if doc_indices is None else doc_indices
        )
        use_alias = self.sampler == "alias_cholesky"

        for d in target_docs:
            doc = self._docs_word_ids[d]
            z_d = self._assignments[d]
            n_tokens = int(doc.shape[0])
            for i in range(n_tokens):
                w = int(doc[i])
                v = embeddings[w]
                k_old = int(z_d[i])

                # 1. Remove token from old topic (rank-1 downdate before stat decrement)
                self._n_kd[d, k_old] -= 1
                if self._n_kd[d, k_old] == 0:
                    self._active_remove(d, k_old)
                ts.remove_vector(k_old, v)

                # 2. Sample new topic using configured sampler
                if use_alias:
                    k_new = self._sample_token_alias_cholesky(d, w, v, k_old)
                else:
                    k_new = self._sample_token_cholesky(d, v)

                # 3. Assign token to new topic (rank-1 update after stat increment)
                z_d[i] = k_new
                if self._n_kd[d, k_new] == 0:
                    self._active_add(d, k_new)
                self._n_kd[d, k_new] += 1
                ts.add_vector(k_new, v)

        self._n_iters_run += 1
        # Periodically recompute Cholesky factors from Eq. (3) to eliminate numerical drift
        if self.recompute_every > 0 and self._n_iters_run % self.recompute_every == 0:
            ts.recompute_cholesky()

    def _extract_assignments(self) -> List[np.ndarray]:
        """Return defensive copies of token-level topic assignments across retained documents.

        Implements the abstract contract of ``GibbsClusterer``.

        Output:
            List[np.ndarray]: List of 1D int64 arrays containing topic labels per token.
        """
        return [z.copy() for z in self._assignments]

    def fit(
        self,
        data: Any,
        n_iters: int = 50,
        *,
        embeddings: Optional[ArrayLike] = None,
        track_log_likelihood: bool = True,
        **kwargs: Any,
    ) -> GaussianLDA:
        """Fit the Gaussian LDA model from scratch via Collapsed Gibbs Sampling.

        Input:
            data (Any): Training documents (1D word IDs or 2D embedding matrices).
            n_iters (int): Number of Gibbs sweeps (>= 1, default 50).
            embeddings (Optional[ArrayLike]): Vocabulary embedding table (V, M) if not set in __init__.
            track_log_likelihood (bool): Record collapsed log-likelihood after each sweep.

        Output:
            GaussianLDA: Fitted ``self`` instance.

        Raises:
            ValueError: If n_iters < 1 or input data is invalid.
        """
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {n_iters}.")

        self._initialize_state(data, embeddings=embeddings, **kwargs)
        self.log_likelihood_history_ = []

        for iteration in range(n_iters):
            self._gibbs_step()
            ll = self.log_likelihood() if track_log_likelihood else None
            if ll is not None:
                self.log_likelihood_history_.append(ll)
            self.event_bus.emit(
                "gibbs_iteration",
                {"iteration": iteration, "log_likelihood": ll},
            )

        self.last_batch_theta_ = self.doc_topic_distribution()
        self.last_batch_assignments_ = self._extract_assignments()
        return self

    def partial_fit(
        self,
        data: Any,
        n_iters: int = 10,
        *,
        embeddings: Optional[ArrayLike] = None,
        new_embeddings: Optional[ArrayLike] = None,
        retain_docs: bool = True,
    ) -> GaussianLDA:
        """Update topic parameters online on a new mini-batch of documents (G-LDA online mode).

        Supports dynamic vocabulary expansion for newly arriving OOV words via
        ``new_embeddings`` or by passing raw 2D vector documents directly.

        Input:
            data (Any): New mini-batch of documents (1D word IDs or 2D embedding matrices).
            n_iters (int): Local Gibbs sweeps on the incoming mini-batch (>= 1, default 10).
            embeddings (Optional[ArrayLike]): Initial vocabulary table (only used on first call).
            new_embeddings (Optional[ArrayLike]): New OOV word vectors (V_new, M) to append.
            retain_docs (bool): Keep batch document statistics in corpus history if True;
                release temporary per-document buffers while retaining topic_state updates if False.

        Output:
            GaussianLDA: Updated ``self`` instance (sets ``last_batch_theta_`` of shape (B, K)).

        Raises:
            ValueError: If n_iters < 1 or input shapes are invalid.
        """
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {n_iters}.")

        if not self.is_fitted_:
            return self.fit(data, n_iters=n_iters, embeddings=embeddings)

        assert self.topic_state is not None and self.embeddings is not None
        batch_docs = self._prepare_corpus(
            data,
            new_embeddings=new_embeddings,
            allow_vocab_init=False,
        )
        n_old = len(self._docs_word_ids)
        n_batch = len(batch_docs)
        n_total = n_old + n_batch

        # Extend per-document storage for the incoming mini-batch
        new_n_kd = np.zeros((n_total, self.n_topics), dtype=np.int64)
        new_active_ks = np.empty((n_total, self.n_topics), dtype=np.int64)
        new_active_pos = np.full((n_total, self.n_topics), -1, dtype=np.int64)
        new_active_len = np.zeros(n_total, dtype=np.int64)

        if n_old > 0:
            new_n_kd[:n_old] = self._n_kd
            new_active_ks[:n_old] = self._active_ks
            new_active_pos[:n_old] = self._active_pos
            new_active_len[:n_old] = self._active_len

        self._n_kd = new_n_kd
        self._active_ks = new_active_ks
        self._active_pos = new_active_pos
        self._active_len = new_active_len

        ts = self.topic_state
        batch_tokens = 0
        for offset, doc in enumerate(batch_docs):
            d = n_old + offset
            z_d = self.rng.integers(0, self.n_topics, size=doc.shape[0], dtype=np.int64)
            self._docs_word_ids.append(doc)
            self._assignments.append(z_d)
            batch_tokens += int(doc.shape[0])
            for i in range(doc.shape[0]):
                w = int(doc[i])
                k = int(z_d[i])
                if self._n_kd[d, k] == 0:
                    self._active_add(d, k)
                self._n_kd[d, k] += 1
                ts.add_vector(k, self.embeddings[w])

        self._total_tokens += batch_tokens
        # Invalidate alias tables after topic_state absorbs the new mini-batch
        self._alias_tables = [None] * int(self.embeddings.shape[0])

        batch_range = range(n_old, n_total)
        for _ in range(n_iters):
            self._gibbs_step(doc_indices=batch_range)
        ts.recompute_cholesky()

        # Extract topic distributions and token assignments for this mini-batch
        batch_n_kd = self._n_kd[n_old:n_total]
        batch_lens = batch_n_kd.sum(axis=1, keepdims=True).astype(np.float64)
        self.last_batch_theta_ = (batch_n_kd + self.alpha_vec[None, :]) / (
            batch_lens + self.alpha_sum
        )
        self.last_batch_assignments_ = [z.copy() for z in self._assignments[n_old:n_total]]

        if not retain_docs:
            # Drop temporary per-document buffers while preserving global topic_state updates
            self._docs_word_ids = self._docs_word_ids[:n_old]
            self._assignments = self._assignments[:n_old]
            self._n_kd = self._n_kd[:n_old]
            self._active_ks = self._active_ks[:n_old]
            self._active_pos = self._active_pos[:n_old]
            self._active_len = self._active_len[:n_old]

        self.event_bus.emit(
            "online_batch_updated",
            {
                "batch_docs": n_batch,
                "batch_tokens": batch_tokens,
                "total_tokens": self._total_tokens,
                "vocab_size": self.vocab_size,
            },
        )
        return self

    def infer_document(
        self,
        doc_vecs: ArrayLike,
        n_iters: int = 30,
        burn_in: int = 10,
        *,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Infer the posterior topic distribution of an unseen document (G-LDA fix mode, OOV-ready).

        Keeps ``topic_state`` strictly frozen; precomputes the ``(N_d, K)`` log Student-t
        predictive matrix once before running local Gibbs sweeps over document counts.

        Input:
            doc_vecs (ArrayLike): 2D embedding matrix (N_d, M) (np.ndarray or torch.Tensor,
                including arbitrary OOV vectors) OR 1D integer word_ids (N_d,).
            n_iters (int): Total inference Gibbs iterations (>= 1, default 30).
            burn_in (int): Burn-in iterations to discard (0 <= burn_in < n_iters, default 10).
            seed (Optional[int]): Optional local seed for deterministic inference without
                mutating ``self.rng``.

        Output:
            np.ndarray: Posterior topic probability vector of shape (K,), float64, summing to 1.

        Raises:
            RuntimeError: If the model has not been fitted yet.
            ValueError: If n_iters/burn_in are invalid or embedding dimension M mismatches.
        """
        if not self.is_fitted_ or self.topic_state is None or self._dim is None:
            raise RuntimeError("Model must be fitted before calling infer_document().")
        if n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {n_iters}.")
        if burn_in < 0 or burn_in >= n_iters:
            raise ValueError(
                f"burn_in must satisfy 0 <= burn_in < n_iters ({n_iters}), got {burn_in}."
            )

        raw = doc_vecs.detach().cpu().numpy() if isinstance(doc_vecs, torch.Tensor) else doc_vecs
        arr = np.asarray(raw)

        if arr.ndim == 1:
            if arr.size == 0:
                return (self.alpha_vec / self.alpha_sum).copy()
            if arr.dtype != np.bool_ and np.issubdtype(arr.dtype, np.integer):
                assert self.embeddings is not None
                word_ids = _to_word_ids_1d(arr, vocab_size=int(self.embeddings.shape[0]))
                V_doc = self.embeddings[word_ids]
            else:
                raise ValueError(
                    "infer_document expects a 2D (N_d, M) vector array or 1D integer word_ids."
                )
        else:
            V_doc = _to_float64_2d(arr, name="doc_vecs", allow_empty_rows=True)
            if int(V_doc.shape[1]) != self._dim:
                raise ValueError(
                    f"doc_vecs feature dim {V_doc.shape[1]} != model dim {self._dim}."
                )

        n_tokens = int(V_doc.shape[0])
        if n_tokens == 0:
            return (self.alpha_vec / self.alpha_sum).copy()

        # Precompute (N_d, K) predictive log-density matrix once using BLAS dtrsm
        ts = self.topic_state
        log_pred = np.empty((n_tokens, self.n_topics), dtype=np.float64)
        for k in range(self.n_topics):
            log_pred[:, k] = log_multivariate_t_batch(
                V_doc,
                ts.mu_k[k],
                ts.L_psi[k],
                float(ts.kappa_k[k]),
                float(ts.nu_k[k]),
            )

        local_rng = self.rng if seed is None else np.random.default_rng(seed)
        z_d = local_rng.integers(0, self.n_topics, size=n_tokens, dtype=np.int64)
        n_d = np.bincount(z_d, minlength=self.n_topics).astype(np.float64)

        theta_acc = np.zeros(self.n_topics, dtype=np.float64)
        denom = float(n_tokens) + self.alpha_sum

        for t in range(n_iters):
            for i in range(n_tokens):
                k_old = int(z_d[i])
                n_d[k_old] -= 1.0
                log_p = np.log(n_d + self.alpha_vec) + log_pred[i]
                probs = np.exp(log_p - float(logsumexp(log_p)))
                idx = int(
                    np.searchsorted(np.cumsum(probs), float(local_rng.random()), side="right")
                )
                k_new = min(idx, self.n_topics - 1)
                n_d[k_new] += 1.0
                z_d[i] = k_new

            if t >= burn_in:
                theta_acc += (n_d + self.alpha_vec) / denom

        return theta_acc / float(n_iters - burn_in)

    def infer_documents(
        self,
        docs: Sequence[ArrayLike],
        n_iters: int = 30,
        burn_in: int = 10,
        *,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Infer posterior topic distributions for a batch of unseen documents (G-LDA fix).

        Input:
            docs (Sequence[ArrayLike]): Sequence of documents (2D vector matrices or 1D word IDs).
            n_iters (int): Gibbs iterations per document (>= 1, default 30).
            burn_in (int): Burn-in iterations to discard (default 10).
            seed (Optional[int]): Optional base seed for reproducible batch inference.

        Output:
            np.ndarray: Matrix of topic distributions of shape (len(docs), K), float64.
        """
        if len(docs) == 0:
            return np.empty((0, self.n_topics), dtype=np.float64)
        out = np.empty((len(docs), self.n_topics), dtype=np.float64)
        seed_rng = None if seed is None else np.random.default_rng(seed)
        for idx, doc in enumerate(docs):
            doc_seed = None if seed_rng is None else int(seed_rng.integers(0, 2**31 - 1))
            out[idx] = self.infer_document(
                doc, n_iters=n_iters, burn_in=burn_in, seed=doc_seed
            )
        return out

    def log_likelihood(self) -> float:
        """Compute exact collapsed joint log-likelihood log p(V, z | alpha, zeta) in O(KM + |D|K).

        Sums the closed-form Dirichlet-Multinomial marginal log p(z | alpha) and the
        NIW-Gaussian marginal log p(V | z, zeta).

        Output:
            float: Current collapsed log-likelihood of the fitted state.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self.is_fitted_ or self.topic_state is None:
            raise RuntimeError("Model must be fitted before calling log_likelihood().")

        ts = self.topic_state
        M = ts.M

        # 1. Dirichlet-Multinomial marginal: log p(z | alpha)
        ll_dirichlet = 0.0
        if self._n_kd.shape[0] > 0:
            doc_lens = self._n_kd.sum(axis=1).astype(np.float64)
            ll_dirichlet = float(
                np.sum(gammaln(self.alpha_sum) - gammaln(self.alpha_sum + doc_lens))
                + np.sum(
                    gammaln(self._n_kd + self.alpha_vec[None, :])
                    - gammaln(self.alpha_vec[None, :])
                )
            )

        # 2. NIW-Gaussian marginal: sum_k log p(V_k | zeta)
        log_det_psi0 = 2.0 * float(np.sum(np.log(np.diagonal(ts.L_psi0))))
        lgamma_nu0 = float(multigammaln(0.5 * ts.nu0, M))

        ll_niw = 0.0
        for k in range(self.n_topics):
            nk = int(ts.N_k[k])
            if nk == 0:
                continue
            log_det_psik = 2.0 * float(np.sum(np.log(np.diagonal(ts.L_psi[k]))))
            ll_niw += (
                -0.5 * float(nk * M) * _LOG_PI
                + 0.5 * float(M) * math.log(ts.kappa0 / float(ts.kappa_k[k]))
                + 0.5 * ts.nu0 * log_det_psi0
                - 0.5 * float(ts.nu_k[k]) * log_det_psik
                + float(multigammaln(0.5 * float(ts.nu_k[k]), M))
                - lgamma_nu0
            )

        return float(ll_dirichlet + ll_niw)

    def get_top_words(
        self,
        topic_id: int,
        vocab: Sequence[str],
        top_n: int = 15,
    ) -> List[Tuple[str, float]]:
        """Rank vocabulary words descending by posterior predictive Student-t density for topic_id.

        Input:
            topic_id (int): Topic index (0 <= topic_id < K).
            vocab (Sequence[str]): Vocabulary strings matching self.embeddings length (len == V).
            top_n (int): Maximum number of top words to return (>= 1, default 15).

        Output:
            List[Tuple[str, float]]: List of (word, log_density) tuples sorted descending.

        Raises:
            RuntimeError: If the model has not been fitted yet.
            ValueError: If topic_id is out of range, len(vocab) != V, or top_n < 1.
        """
        if not self.is_fitted_ or self.topic_state is None or self.embeddings is None:
            raise RuntimeError("Model must be fitted before calling get_top_words().")
        if topic_id < 0 or topic_id >= self.n_topics:
            raise ValueError(
                f"topic_id must be in [0, {self.n_topics - 1}], got {topic_id}."
            )
        if len(vocab) != int(self.embeddings.shape[0]):
            raise ValueError(
                f"len(vocab)={len(vocab)} does not match embeddings size {self.embeddings.shape[0]}."
            )
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}.")

        ts = self.topic_state
        scores = log_multivariate_t_batch(
            self.embeddings,
            ts.mu_k[topic_id],
            ts.L_psi[topic_id],
            float(ts.kappa_k[topic_id]),
            float(ts.nu_k[topic_id]),
        )
        limit = min(int(top_n), len(vocab))
        top_indices = np.argsort(scores)[::-1][:limit]
        return [(str(vocab[int(i)]), float(scores[int(i)])) for i in top_indices]

    def doc_topic_distribution(self) -> np.ndarray:
        """Compute posterior document-topic matrix hat_theta of shape (|D|, K) for retained docs.

        Output:
            np.ndarray: Float64 probability matrix of shape (n_docs, K) with unit row sums.

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "Model must be fitted before calling doc_topic_distribution()."
            )
        if self._n_kd.shape[0] == 0:
            return np.empty((0, self.n_topics), dtype=np.float64)
        doc_lens = self._n_kd.sum(axis=1, keepdims=True).astype(np.float64)
        return (self._n_kd + self.alpha_vec[None, :]) / (doc_lens + self.alpha_sum)

    def predict(self, doc_vecs: ArrayLike, **kwargs: Any) -> int:
        """Predict the dominant topic label for a document or a single word embedding vector.

        Input:
            doc_vecs (ArrayLike): Single 1D float vector (M,), 2D matrix (N_d, M), or 1D word IDs.
            **kwargs: Forwarded to ``infer_document()`` (n_iters, burn_in, seed).

        Output:
            int: Topic index with highest posterior probability in [0, K - 1].
        """
        raw = doc_vecs.detach().cpu().numpy() if isinstance(doc_vecs, torch.Tensor) else doc_vecs
        arr = np.asarray(raw)
        # Wrap a single 1D float vector (M,) into a 1-token document (1, M)
        if (
            arr.ndim == 1
            and arr.size > 0
            and not np.issubdtype(arr.dtype, np.integer)
            and self._dim is not None
            and arr.shape[0] == self._dim
        ):
            doc_input: ArrayLike = arr.reshape(1, self._dim)
        else:
            doc_input = doc_vecs

        theta = self.infer_document(doc_input, **kwargs)
        return int(np.argmax(theta))

    def get_state(self) -> Dict[str, Any]:
        """Export model metadata and summary statistics per the ``BaseClusterer`` contract.

        Output:
            Dict[str, Any]: Dictionary of fitted status, counts, log-likelihood, and parameters.
        """
        topic_counts = (
            []
            if self.topic_state is None
            else [int(c) for c in self.topic_state.N_k.tolist()]
        )
        last_ll = (
            self.log_likelihood_history_[-1]
            if self.log_likelihood_history_
            else (self.log_likelihood() if self.is_fitted_ else None)
        )
        return {
            "is_fitted": self.is_fitted_,
            "n_topics": self.n_topics,
            "dim": self._dim,
            "vocab_size": self.vocab_size,
            "n_docs": len(self._docs_word_ids),
            "total_tokens": self._total_tokens,
            "n_iters_run": self._n_iters_run,
            "sampler": self.sampler,
            "topic_counts": topic_counts,
            "last_log_likelihood": last_ll,
            "params": {
                "n_topics": self.n_topics,
                "alpha": self.alpha_vec.tolist(),
                "kappa": self.kappa,
                "nu": self.nu,
                "psi_scale": self.psi_scale,
                "sampler": self.sampler,
                "mh_steps": self.mh_steps,
                "recompute_every": self.recompute_every,
                "seed": self.seed,
            },
        }
