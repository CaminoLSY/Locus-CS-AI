"""Synthetic tasks and fixed orthonormal embeddings for both panels.

Basis construction
------------------
For a state dimension ``d`` we draw a deterministic random orthogonal matrix (QR of
a standard normal matrix, seed 12345 by default, column signs fixed) and use its
rows as mutually orthonormal vectors in ``R^d``.  The first rows are key identity
codes, the next rows are value-class vectors, and the final two rows are write and
query role codes.  Every token embedding is a sum of fixed basis vectors; no
embedding table is learned.

Panel A (in-context retention and selective overwrite)
------------------------------------------------------
``C`` context blocks; each block writes ``M`` keys (``m_shared = floor(overlap * M + 0.5)``
drawn without replacement from the global shared pool of ``K_shared`` keys and the
rest from the block's private pool of ``K_priv`` keys), then issues ``n_q`` queries
drawn uniformly from all keys written so far.  A write supplies the key code, the
value-class code, and the write role; a query supplies the key code and the query
role.  The ground-truth target is the value class of the most recent write of that
key; ``age`` is the number of blocks since that write; a key is ``untouched`` if it
has been written exactly once so far and ``multiwrite`` if written at least twice.
For multi-write queries ``prev_class`` stores the value class of the previous write.

Panel B (weight-level sequential tasks)
---------------------------------------
``C_w`` tasks, each owning ``K_task`` disjoint key codes (no task identifier is
provided).  Each task has a fixed random mapping ``pi_t: key -> value class`` drawn
from ``V_val`` classes.  A sequence writes ``M_b`` distinct keys of task ``t`` (in
random order) with their mapped value classes, then asks ``n_qb`` queries sampled
from those written keys.  Sequences are short (``T_b = M_b + n_qb``) and tasks are
learned one after another by gradient descent on the shared weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class Basis:
    """Fixed orthonormal token embedding vectors of dimension ``d``."""

    d: int
    n_keys: int
    n_values: int
    key_basis: torch.Tensor  # (n_keys, d)
    value_basis: torch.Tensor  # (n_values, d)
    role_write: torch.Tensor  # (d,)
    role_query: torch.Tensor  # (d,)

    def to(self, device: torch.device | str) -> Basis:
        return Basis(
            d=self.d,
            n_keys=self.n_keys,
            n_values=self.n_values,
            key_basis=self.key_basis.to(device),
            value_basis=self.value_basis.to(device),
            role_write=self.role_write.to(device),
            role_query=self.role_query.to(device),
        )


def make_basis(d: int, n_keys: int, n_values: int, seed: int = 12345) -> Basis:
    """Create ``n_keys`` key codes, ``n_values`` value codes, and two role codes."""
    if d < 1:
        raise ValueError(f"d must be >= 1, got {d}")
    if n_keys < 1:
        raise ValueError(f"n_keys must be >= 1, got {n_keys}")
    if n_values < 2:
        raise ValueError(f"V_val (n_values) must be >= 2, got {n_values}")
    needed = n_keys + n_values + 2
    if needed > d:
        raise ValueError(f"Basis needs {needed} mutually orthogonal slots but d={d}")
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((d, d))
    q, r = np.linalg.qr(matrix)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    rows = np.ascontiguousarray(q.T, dtype=np.float32)  # rows are orthonormal
    key_basis = torch.from_numpy(rows[:n_keys].copy())
    value_basis = torch.from_numpy(rows[n_keys : n_keys + n_values].copy())
    role_write = torch.from_numpy(rows[n_keys + n_values].copy())
    role_query = torch.from_numpy(rows[n_keys + n_values + 1].copy())
    return Basis(
        d=d,
        n_keys=n_keys,
        n_values=n_values,
        key_basis=key_basis,
        value_basis=value_basis,
        role_write=role_write,
        role_query=role_query,
    )


def build_token_inputs(
    basis: Basis,
    key_ids: torch.Tensor,
    value_ids: torch.Tensor,
    is_query: torch.Tensor,
) -> torch.Tensor:
    """Map integer token descriptors to continuous inputs ``(..., d)``.

    Write tokens add ``key + value + write_role``; query tokens add
    ``key + query_role``.  ``value_ids`` are ignored at query positions.
    """
    write_mask = (~is_query).to(basis.key_basis.dtype).unsqueeze(-1)
    role = torch.where(is_query.unsqueeze(-1), basis.role_query, basis.role_write)
    return basis.key_basis[key_ids] + basis.value_basis[value_ids] * write_mask + role


@dataclass
class PanelABatch:
    """Batch of Panel A sequences (numpy arrays, leading dimension B)."""

    key_ids: np.ndarray  # (B, T) int64
    value_ids: np.ndarray  # (B, T) int64, 0 at query positions
    is_query: np.ndarray  # (B, T) bool
    targets: np.ndarray  # (B, T) int64, -100 at write positions
    age: np.ndarray  # (B, T) int64, -1 at write positions
    untouched: np.ndarray  # (B, T) bool
    multiwrite: np.ndarray  # (B, T) bool
    prev_class: np.ndarray  # (B, T) int64, -1 at writes and first-write keys

    @property
    def batch_size(self) -> int:
        return int(self.key_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.key_ids.shape[1])


def build_panel_a_sequence(
    writes_per_block: Sequence[Sequence[tuple[int, int]]],
    queries_per_block: Sequence[Sequence[int]],
    k_shared: int,
    k_priv: int,
    n_values: int,
) -> PanelABatch:
    """Build one Panel A sequence from explicit writes and queries.

    ``writes_per_block[c]`` is a list of ``(global_key_id, value_class)`` pairs and
    ``queries_per_block[c]`` is a list of global key ids queried after block ``c``'s
    writes.  Global key ids are ``0 .. k_shared - 1`` for shared keys and
    ``k_shared + c * k_priv + slot`` for private keys of context ``c``.  This pure
    builder is also used by the unit tests to check target/age/stale bookkeeping on
    hand-built sequences.
    """
    if k_shared < 1 or k_priv < 1:
        raise ValueError("k_shared and k_priv must be >= 1")
    if n_values < 2:
        raise ValueError(f"V_val must be >= 2, got {n_values}")
    n_blocks = len(writes_per_block)
    if n_blocks < 1:
        raise ValueError("writes_per_block must contain at least one block")
    if len(queries_per_block) != n_blocks:
        raise ValueError("writes_per_block and queries_per_block must have equal length")
    m = len(writes_per_block[0])
    n_q = len(queries_per_block[0])
    if m < 1 or n_q < 1:
        raise ValueError("Each block needs at least one write and one query")
    for writes, queries in zip(writes_per_block, queries_per_block):
        if len(writes) != m or len(queries) != n_q:
            raise ValueError("All blocks must have the same number of writes and queries")

    n_keys = k_shared + n_blocks * k_priv
    seq_len = n_blocks * (m + n_q)
    key_ids = np.zeros(seq_len, dtype=np.int64)
    value_ids = np.zeros(seq_len, dtype=np.int64)
    is_query = np.zeros(seq_len, dtype=bool)
    targets = np.full(seq_len, -100, dtype=np.int64)
    age = np.full(seq_len, -1, dtype=np.int64)
    untouched = np.zeros(seq_len, dtype=bool)
    multiwrite = np.zeros(seq_len, dtype=bool)
    prev_out = np.full(seq_len, -1, dtype=np.int64)

    last_class = np.full(n_keys, -1, dtype=np.int64)
    prev_class = np.full(n_keys, -1, dtype=np.int64)
    last_block = np.full(n_keys, -1, dtype=np.int64)
    write_count = np.zeros(n_keys, dtype=np.int64)

    pos = 0
    for c in range(n_blocks):
        for key, val in writes_per_block[c]:
            key = int(key)
            val = int(val)
            if not 0 <= key < n_keys:
                raise ValueError(f"Key id {key} outside [0, {n_keys})")
            if not 0 <= val < n_values:
                raise ValueError(f"Value class {val} outside [0, {n_values})")
            key_ids[pos] = key
            value_ids[pos] = val
            is_query[pos] = False
            if write_count[key] > 0:
                prev_class[key] = last_class[key]
            write_count[key] += 1
            last_class[key] = val
            last_block[key] = c
            pos += 1
        for key in queries_per_block[c]:
            key = int(key)
            if not 0 <= key < n_keys:
                raise ValueError(f"Key id {key} outside [0, {n_keys})")
            if write_count[key] == 0:
                raise ValueError(f"Query on key {key} before its first write")
            key_ids[pos] = key
            value_ids[pos] = 0
            is_query[pos] = True
            targets[pos] = last_class[key]
            age[pos] = c - last_block[key]
            untouched[pos] = write_count[key] == 1
            multiwrite[pos] = write_count[key] >= 2
            if write_count[key] >= 2:
                prev_out[pos] = prev_class[key]
            pos += 1

    return PanelABatch(
        key_ids=key_ids[None, :],
        value_ids=value_ids[None, :],
        is_query=is_query[None, :],
        targets=targets[None, :],
        age=age[None, :],
        untouched=untouched[None, :],
        multiwrite=multiwrite[None, :],
        prev_class=prev_out[None, :],
    )


def _stack_panel_a(batches: list[PanelABatch]) -> PanelABatch:
    return PanelABatch(
        key_ids=np.stack([b.key_ids[0] for b in batches], axis=0),
        value_ids=np.stack([b.value_ids[0] for b in batches], axis=0),
        is_query=np.stack([b.is_query[0] for b in batches], axis=0),
        targets=np.stack([b.targets[0] for b in batches], axis=0),
        age=np.stack([b.age[0] for b in batches], axis=0),
        untouched=np.stack([b.untouched[0] for b in batches], axis=0),
        multiwrite=np.stack([b.multiwrite[0] for b in batches], axis=0),
        prev_class=np.stack([b.prev_class[0] for b in batches], axis=0),
    )


class PanelAGenerator:
    """Random Panel A sequence generator."""

    def __init__(self, C: int, M: int, n_q: int, K_shared: int, K_priv: int, V_val: int) -> None:
        for name, value in (("C", C), ("M", M), ("n_q", n_q), ("K_shared", K_shared), ("K_priv", K_priv)):
            if int(value) < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if int(V_val) < 2:
            raise ValueError(f"V_val must be >= 2, got {V_val}")
        if int(M) > int(K_shared) or int(M) > int(K_priv):
            raise ValueError("M must not exceed K_shared or K_priv so every overlap is feasible")
        self.C = int(C)
        self.M = int(M)
        self.n_q = int(n_q)
        self.K_shared = int(K_shared)
        self.K_priv = int(K_priv)
        self.V_val = int(V_val)
        self.n_keys = self.K_shared + self.C * self.K_priv
        self.seq_len = self.C * (self.M + self.n_q)

    def m_shared(self, overlap: float) -> int:
        overlap = float(overlap)
        if not np.isfinite(overlap) or overlap < 0.0 or overlap > 1.0:
            raise ValueError(f"overlap must lie in [0, 1], got {overlap}")
        return int(np.floor(overlap * self.M + 0.5))

    def sample_sequence(self, rng: np.random.Generator, overlap: float) -> PanelABatch:
        m_shared = self.m_shared(overlap)
        written = np.zeros(self.n_keys, dtype=bool)
        writes: list[list[tuple[int, int]]] = []
        queries: list[list[int]] = []
        for c in range(self.C):
            if m_shared > 0:
                shared = rng.choice(self.K_shared, size=m_shared, replace=False).astype(np.int64)
            else:
                shared = np.empty(0, dtype=np.int64)
            n_private = self.M - m_shared
            private = self.K_shared + c * self.K_priv + rng.choice(self.K_priv, size=n_private, replace=False)
            keys = np.concatenate([shared, private.astype(np.int64)])
            rng.shuffle(keys)
            values = rng.integers(0, self.V_val, size=self.M, dtype=np.int64)
            writes.append([(int(k), int(v)) for k, v in zip(keys, values)])
            written[keys] = True
            seen = np.flatnonzero(written)
            qkeys = seen[rng.integers(0, len(seen), size=self.n_q)]
            queries.append([int(k) for k in qkeys])
        return build_panel_a_sequence(writes, queries, self.K_shared, self.K_priv, self.V_val)

    def sample_batch(self, batch_size: int, overlap: float, rng: np.random.Generator) -> PanelABatch:
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.m_shared(overlap)  # validate overlap before sampling
        batches = [self.sample_sequence(rng, overlap) for _ in range(int(batch_size))]
        return _stack_panel_a(batches)


@dataclass
class PanelBBatch:
    """Batch of Panel B sequences from a single task (numpy arrays)."""

    key_ids: np.ndarray  # (B, T) int64, global key ids
    value_ids: np.ndarray  # (B, T) int64, 0 at query positions
    is_query: np.ndarray  # (B, T) bool
    targets: np.ndarray  # (B, T) int64, -100 at write positions

    @property
    def batch_size(self) -> int:
        return int(self.key_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.key_ids.shape[1])


class PanelBGenerator:
    """Random Panel B task and sequence generator."""

    def __init__(self, C_w: int, K_task: int, M_b: int, n_qb: int, V_val: int) -> None:
        for name, value in (("C_w", C_w), ("K_task", K_task), ("M_b", M_b), ("n_qb", n_qb)):
            if int(value) < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if int(V_val) < 2:
            raise ValueError(f"V_val must be >= 2, got {V_val}")
        if int(M_b) > int(K_task):
            raise ValueError("M_b must not exceed K_task so writes are distinct keys")
        self.C_w = int(C_w)
        self.K_task = int(K_task)
        self.M_b = int(M_b)
        self.n_qb = int(n_qb)
        self.V_val = int(V_val)
        self.n_keys = self.C_w * self.K_task
        self.seq_len = self.M_b + self.n_qb

    def make_mappings(self, seed: int) -> np.ndarray:
        """Fixed per-task target maps ``pi_t`` of shape ``(C_w, K_task)``."""
        rng = np.random.default_rng(seed)
        return rng.integers(0, self.V_val, size=(self.C_w, self.K_task), dtype=np.int64)

    def sample_batch(
        self,
        task: int,
        batch_size: int,
        mapping: np.ndarray,
        rng: np.random.Generator,
    ) -> PanelBBatch:
        if not 0 <= int(task) < self.C_w:
            raise ValueError(f"task must be in [0, {self.C_w}), got {task}")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        mapping = np.asarray(mapping, dtype=np.int64)
        if mapping.shape != (self.K_task,):
            raise ValueError(f"mapping must have shape ({self.K_task},), got {mapping.shape}")
        if np.any(mapping < 0) or np.any(mapping >= self.V_val):
            raise ValueError("mapping entries must be valid value classes")

        batch = int(batch_size)
        seq_len = self.seq_len
        key_ids = np.zeros((batch, seq_len), dtype=np.int64)
        value_ids = np.zeros((batch, seq_len), dtype=np.int64)
        is_query = np.zeros((batch, seq_len), dtype=bool)
        targets = np.full((batch, seq_len), -100, dtype=np.int64)
        key_offset = int(task) * self.K_task
        for b in range(batch):
            slots = rng.choice(self.K_task, size=self.M_b, replace=False).astype(np.int64)
            rng.shuffle(slots)
            q_slots = slots[rng.integers(0, self.M_b, size=self.n_qb)]
            write_keys = key_offset + slots
            key_ids[b, : self.M_b] = write_keys
            value_ids[b, : self.M_b] = mapping[slots]
            key_ids[b, self.M_b :] = key_offset + q_slots
            is_query[b, self.M_b :] = True
            targets[b, self.M_b :] = mapping[q_slots]
        return PanelBBatch(key_ids=key_ids, value_ids=value_ids, is_query=is_query, targets=targets)
