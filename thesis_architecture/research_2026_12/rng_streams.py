"""Separate, order-independent random streams (plan P3, P4; spec 3a.4).

Problem in the old code: measurement noise was drawn from the global RNG after
method-specific draws, so equal seeds did not give paired noise across methods.

Here every random quantity comes from its own stream, derived deterministically from
``(family, shape, seed, stream)`` by sha256:

- ``start``    the common truth-independent start point (uniform on [lo, hi]^2)
- ``noise``    measurement noise, **indexed by observation number**: the k-th observation of a
               mission always gets the same noise value, whatever the planner did before.
               Identical observation layouts therefore get identical noise across methods.
- ``planner``  network sampling, random walk, candidate generation
- ``solver``   SVGD noise, restarts

``family`` is the pairing key, not the run id: all runs that must be paired with each other
(e.g. E1.1 and the factorial cells of E1.4 that reuse it) use the same family (e.g. ``'E1'``).
"""
from __future__ import annotations

import hashlib

import numpy as np

__all__ = ['STREAMS', 'stream_seed', 'RngStreams', 'IndexedNoise', 'common_start']

STREAMS = ('start', 'noise', 'planner', 'solver')
_NOISE_CHUNK = 1024


def stream_seed(family: str, shape: str, seed: int, stream: str) -> int:
    """63-bit seed for one stream (fits torch.Generator.manual_seed)."""
    if stream not in STREAMS and not stream.startswith('aux:'):
        raise ValueError(f'unknown stream {stream!r}; use one of {STREAMS} or "aux:<name>"')
    key = f'{family}\x1f{shape}\x1f{int(seed)}\x1f{stream}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') & ((1 << 63) - 1)


class IndexedNoise:
    """Standard-normal noise where value k depends only on (stream seed, k).

    Values are generated in chunks of 1024 from ``default_rng([seed, chunk])`` and cached, so
    asking for indices in any order or in any batching gives the same numbers.
    """

    def __init__(self, seed: int, sigma: float = 1.0):
        self.seed = int(seed)
        self.sigma = float(sigma)
        self._chunks: dict[int, np.ndarray] = {}

    def _chunk(self, c: int) -> np.ndarray:
        if c not in self._chunks:
            self._chunks[c] = np.random.default_rng([self.seed, c]).standard_normal(_NOISE_CHUNK)
        return self._chunks[c]

    def values(self, start: int, n: int) -> np.ndarray:
        """sigma * eps_k for k = start .. start+n-1 (float64)."""
        if start < 0 or n < 0:
            raise ValueError('start and n must be non-negative')
        idx = np.arange(start, start + n)
        out = np.empty(n)
        for c in np.unique(idx // _NOISE_CHUNK):
            m = (idx // _NOISE_CHUNK) == c
            out[m] = self._chunk(int(c))[idx[m] % _NOISE_CHUNK]
        return self.sigma * out

    def measure(self, clean_values, start: int) -> np.ndarray:
        """Add the noise of observations start.. to clean sensor readings."""
        clean = np.asarray(clean_values, dtype=np.float64)
        return clean + self.values(start, clean.shape[0])


class RngStreams:
    """All streams of one (family, shape, seed) cell."""

    def __init__(self, family: str, shape: str, seed: int):
        self.family, self.shape, self.seed = str(family), str(shape), int(seed)
        self._np: dict[str, np.random.Generator] = {}

    def seed_of(self, stream: str) -> int:
        return stream_seed(self.family, self.shape, self.seed, stream)

    def numpy(self, stream: str) -> np.random.Generator:
        """Persistent numpy Generator of a stream (same object on repeated calls)."""
        if stream not in self._np:
            self._np[stream] = np.random.default_rng(self.seed_of(stream))
        return self._np[stream]

    def torch(self, stream: str, device='cpu'):
        """Fresh torch.Generator seeded from the stream (new object each call)."""
        import torch
        g = torch.Generator(device=device)
        g.manual_seed(self.seed_of(stream))
        return g

    def noise(self, sigma: float) -> IndexedNoise:
        return IndexedNoise(self.seed_of('noise'), sigma)

    def start(self, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
        return common_start(self.family, self.shape, self.seed, lo, hi)


def common_start(family: str, shape: str, seed: int, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    """Truth-independent start point, uniform on [lo, hi]^2, same for all methods (P3)."""
    rng = np.random.default_rng(stream_seed(family, shape, seed, 'start'))
    return rng.uniform(lo, hi, size=2)
