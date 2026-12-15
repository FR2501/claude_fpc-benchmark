"""Entropy coders (QuantCodes -> Bitstream)."""

from __future__ import annotations

import heapq
import struct
from abc import ABC, abstractmethod

import numpy as np
from pydantic import Field as PydField

from fpcbench.pqe.types import Bitstream, QuantCodes, Stage, StageContext
from fpcbench.registry import Component, ComponentConfig, register


class EntropyCoder(Component, Stage[QuantCodes, Bitstream], ABC):
    """Codes the uint32 symbol stream. Outliers and other side information pass
    through as ``side_info`` sections, so they are always counted in the size."""

    @abstractmethod
    def encode_symbols(self, symbols: np.ndarray) -> bytes: ...

    @abstractmethod
    def decode_symbols(self, data: bytes, n: int) -> np.ndarray: ...

    def forward(self, q: QuantCodes, ctx: StageContext) -> Bitstream:
        side = dict(q.side_info)
        side["outliers"] = q.outliers.astype(q.outliers.dtype.newbyteorder("<")).tobytes()
        return Bitstream(data=self.encode_symbols(q.codes.ravel()), side_info=side)

    def inverse(self, b: Bitstream, ctx: StageContext) -> QuantCodes:
        n = int(np.prod(ctx.shape)) if ctx.shape else 0
        codes = self.decode_symbols(b.data, n).reshape(ctx.shape)
        side = dict(b.side_info)
        out = np.frombuffer(side.pop("outliers", b""), dtype=np.dtype(ctx.dtype).newbyteorder("<"))
        return QuantCodes(codes=codes, outliers=out.astype(ctx.dtype), side_info=side)


# --------------------------------------------------------------------- fixed width


@register("coder", "fixed")
class FixedWidthCoder(EntropyCoder):
    """No entropy coding: each code in the smallest of 8/16/32 bits that fits.
    Useful as a baseline and in front of a general-purpose lossless backend."""

    def encode_symbols(self, symbols):
        m = int(symbols.max()) if symbols.size else 0
        dt = np.uint8 if m < 2**8 else np.uint16 if m < 2**16 else np.uint32
        return bytes([np.dtype(dt).itemsize]) + symbols.astype(np.dtype(dt).newbyteorder("<")).tobytes()

    def decode_symbols(self, data, n):
        if n == 0:
            return np.zeros(0, dtype=np.uint32)
        width = data[0]
        dt = {1: "<u1", 2: "<u2", 4: "<u4"}[width]
        out = np.frombuffer(data, dtype=dt, offset=1, count=n)
        return out.astype(np.uint32)


# --------------------------------------------------------------------- Huffman

_MAX_CODE_LEN = 57  # decoder reads 64-bit windows at arbitrary bit offsets


class HuffmanConfig(ComponentConfig):
    table_bits: int = PydField(
        12, ge=1, le=20, description="decoder lookup-table width; affects speed only, not output"
    )


def _code_lengths(counts: np.ndarray) -> np.ndarray:
    """Huffman code lengths (ties broken deterministically by symbol order)."""
    n = len(counts)
    if n == 1:
        return np.array([1], dtype=np.int64)
    heap = [(int(c), i, (i,)) for i, c in enumerate(counts)]
    heapq.heapify(heap)
    lengths = np.zeros(n, dtype=np.int64)
    tie = n
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        for s in s1:
            lengths[s] += 1
        for s in s2:
            lengths[s] += 1
        heapq.heappush(heap, (c1 + c2, tie, s1 + s2))
        tie += 1
    return lengths


def _canonical_codes(lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical codes in symbol-index order; also returns the (len, index) order."""
    order = np.lexsort((np.arange(len(lengths)), lengths))
    codes = np.zeros(len(lengths), dtype=np.uint64)
    code = 0
    prev = int(lengths[order[0]])
    for i in order:
        L = int(lengths[i])
        code <<= L - prev
        prev = L
        codes[i] = code
        code += 1
    return codes, order


@register("coder", "huffman")
class HuffmanCoder(EntropyCoder):
    """Canonical Huffman over the observed symbols (SZ-style).

    Payload: ``u32 nsym | u64 nbits | u32[nsym] symbols | u8[nsym] lengths | bits``.
    Encoding is vectorized; decoding is a pure-Python loop (about 1-2 M symbols/s),
    so this reference backend is meant for correctness and ratio, not timing.
    """

    Config = HuffmanConfig
    cfg: HuffmanConfig

    def encode_symbols(self, symbols):
        if symbols.size == 0:
            return struct.pack("<IQ", 0, 0)
        syms, counts = np.unique(symbols, return_counts=True)
        lengths = _code_lengths(counts)
        if lengths.max() > _MAX_CODE_LEN:
            raise ValueError("Huffman code too long")
        codes, _ = _canonical_codes(lengths)
        si = np.searchsorted(syms, symbols)
        c = codes[si]
        L = lengths[si]
        nbits = int(L.sum())
        bits = np.empty(nbits, dtype=np.uint8)
        chunk = 1 << 20
        pos = 0
        for a in range(0, symbols.size, chunk):
            lc = L[a : a + chunk]
            cc = c[a : a + chunk]
            tot = int(lc.sum())
            rep = np.repeat(np.arange(lc.size), lc)
            starts = np.cumsum(lc) - lc
            k = np.arange(tot, dtype=np.int64) - np.repeat(starts, lc)
            shift = (lc[rep] - 1 - k).astype(np.uint64)
            bits[pos : pos + tot] = ((cc[rep] >> shift) & np.uint64(1)).astype(np.uint8)
            pos += tot
        header = struct.pack("<IQ", syms.size, nbits)
        return (
            header
            + syms.astype("<u4").tobytes()
            + lengths.astype(np.uint8).tobytes()
            + np.packbits(bits).tobytes()
        )

    def decode_symbols(self, data, n):
        nsym, nbits = struct.unpack_from("<IQ", data, 0)
        if n == 0:
            return np.zeros(0, dtype=np.uint32)
        off = 12
        syms = np.frombuffer(data, dtype="<u4", count=nsym, offset=off)
        off += 4 * nsym
        lengths = np.frombuffer(data, dtype=np.uint8, count=nsym, offset=off).astype(np.int64)
        off += nsym
        buf = bytes(data[off:]) + b"\0" * 8
        codes, order = _canonical_codes(lengths)
        maxlen = int(lengths.max())
        T = min(self.cfg.table_bits, maxlen)
        tsym = [0] * (1 << T)
        tlen = [0] * (1 << T)
        first: dict[int, int] = {}
        first_idx: dict[int, int] = {}
        count: dict[int, int] = {}
        sorted_syms = [int(syms[i]) for i in order]
        for rank, i in enumerate(order):
            L = int(lengths[i])
            code = int(codes[i])
            if L <= T:
                base = code << (T - L)
                for t in range(base, base + (1 << (T - L))):
                    tsym[t] = int(syms[i])
                    tlen[t] = L
            if L not in first:
                first[L] = code
                first_idx[L] = rank
                count[L] = 0
            count[L] += 1
        long_lens = sorted(L for L in first if L > T)
        out = [0] * n
        pos = 0
        mask = (1 << maxlen) - 1
        frombytes = int.from_bytes
        for i in range(n):
            byte = pos >> 3
            win = frombytes(buf[byte : byte + 8], "big")
            bits = (win >> (64 - (pos & 7) - maxlen)) & mask
            t = bits >> (maxlen - T)
            L = tlen[t]
            if L:
                out[i] = tsym[t]
                pos += L
                continue
            for L in long_lens:
                k = (bits >> (maxlen - L)) - first[L]
                if 0 <= k < count[L]:
                    out[i] = sorted_syms[first_idx[L] + k]
                    pos += L
                    break
            else:
                raise ValueError("corrupt Huffman stream")
        if pos != nbits:
            raise ValueError("Huffman stream length mismatch")
        return np.asarray(out, dtype=np.uint32)
