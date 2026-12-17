"""Literal, scalar Python port of SZ3's interpolation compressor (v3.4.0).

Test oracle for fpcbench.pqe.interpolation: same block walk, same loop
structure and boundary branches as ``InterpolationDecomposition.hpp``
(``compress``, ``interpolation``, ``interpolation_1d``,
``interpolation_1d_fastest_dim_first``) and ``LinearQuantizer::
quantize_and_overwrite``, but in float64. Slow; small arrays only.
Returns per-point quantization codes (0 = unpredictable) and the
reconstruction.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

ANCHOR = {1: 4096, 2: 128, 3: 32, 4: 16}


def _lin(a, b):
    return (a + b) / 2


def _lin1(a, b):
    return -0.5 * a + 1.5 * b


def _q1(a, b, c):
    return (3 * a + 6 * b - c) / 8


def _q2(a, b, c):
    return (-a + 6 * b + 3 * c) / 8


def _q3(a, b, c):
    return (3 * a - 10 * b + 15 * c) / 8


def _cub(a, b, c, d):
    return (-a + 9 * b + 9 * c - d) / 16


def sz3_interp(x: np.ndarray, eb: float, method: str = "cubic", direction: int = 0, anchor_stride: int = -1,
               alpha: float = 1.25, beta: float = 2.0, radius: int = 32768, blocksize: int = 32):
    dims = x.shape
    N = len(dims)
    data = x.astype(np.float64).ravel().copy()
    orig = data.copy()
    codes = np.full(data.size, -1, dtype=np.int64)
    offs = [int(np.prod(dims[i + 1:])) for i in range(N)]
    cur = {"eb": eb}

    def quantize(i, pred):
        assert codes[i] == -1, f"point {i} visited twice"
        e = cur["eb"]
        d = orig[i] - pred
        if e > 0:
            scaled = abs(d) / e
            if scaled < radius * 2 - 1:
                q = (int(scaled) + 1) >> 1
                qs = radius - q if d < 0 else radius + q
                rec = pred + 2 * (qs - radius) * e
                if abs(rec - orig[i]) <= e:
                    data[i] = rec
                    codes[i] = qs
                    return
        codes[i] = 0
        data[i] = orig[i]

    A = ANCHOR[N] if anchor_stride < 0 else anchor_stride
    L = -1
    use_anchor = False
    for n in dims:
        L = max(L, math.ceil(math.log2(n)) if n > 1 else 0)
        use_anchor |= n > A
    if not use_anchor:
        A = 0
    if A > 0:
        L = min(L, int(math.log2(A)) + 1)
    seqs = list(itertools.permutations(range(N)))
    if A == 0:
        quantize(0, 0.0)
    else:
        for c in itertools.product(*[range(0, n, A) for n in dims]):
            i = sum(ci * o for ci, o in zip(c, offs))
            codes[i] = 0  # force_save_unpred
        L -= 1

    def interp_1d_old(begin, end, stride):
        n = (end - begin) // stride + 1
        if n <= 1:
            return
        s3, s5 = 3 * stride, 5 * stride
        if method == "linear" or n < 5:
            for i in range(1, n - 1, 2):
                d = begin + i * stride
                quantize(d, _lin(data[d - stride], data[d + stride]))
            if n % 2 == 0:
                d = begin + (n - 1) * stride
                if n < 4:
                    quantize(d, data[d - stride])
                else:
                    quantize(d, _lin1(data[d - s3], data[d - stride]))
        else:
            i = 3
            while i + 3 < n:
                d = begin + i * stride
                quantize(d, _cub(data[d - s3], data[d - stride], data[d + stride], data[d + s3]))
                i += 2
            d = begin + stride
            quantize(d, _q1(data[d - stride], data[d + stride], data[d + s3]))
            d = begin + i * stride
            quantize(d, _q2(data[d - s3], data[d - stride], data[d + stride]))
            if n % 2 == 0:
                d = begin + (n - 1) * stride
                quantize(d, _q3(data[d - s5], data[d - s3], data[d - stride]))

    def foreach(offset, begins, ends, strides, dim_offsets, fn):
        ranges = [range(b, e, s) for b, e, s in zip(begins, ends, strides)]
        for c in itertools.product(*ranges):
            fn(offset + sum(ci * o for ci, o in zip(c, dim_offsets)))

    def interp_fastest(begin_idx, end_idx, direction_dim, strides, math_stride):
        for i in range(N):
            if end_idx[i] < begin_idx[i]:
                return
        mb, me = begin_idx[direction_dim], end_idx[direction_dim]
        n = (me - mb) // math_stride + 1
        if n <= 1:
            return
        stride = math_stride * offs[direction_dim]
        begins = [0] * N
        ends = [end_idx[i] - begin_idx[i] + 1 for i in range(N)]
        dim_offsets = list(offs)
        offset = sum(offs[i] * begin_idx[i] for i in range(N))
        dim_offsets[direction_dim] = stride
        strides = list(strides)
        if method == "linear":
            begins[direction_dim], ends[direction_dim], strides[direction_dim] = 1, n - 1, 2
            foreach(offset, begins, ends, strides, dim_offsets,
                    lambda d: quantize(d, _lin(data[d - stride], data[d + stride])))
            if n % 2 == 0:
                begins[direction_dim], ends[direction_dim] = n - 1, n

                def tail(d):
                    if n < 3:
                        quantize(d, data[d - stride])
                    else:
                        quantize(d, _lin1(data[d - 2 * stride], data[d - stride]))

                foreach(offset, begins, ends, strides, dim_offsets, tail)
        else:
            s3 = 3 * stride
            begins[direction_dim] = 3
            ends[direction_dim] = n - 3 if n >= 3 else 0
            strides[direction_dim] = 2
            foreach(offset, begins, ends, strides, dim_offsets,
                    lambda d: quantize(d, _cub(data[d - s3], data[d - stride], data[d + stride], data[d + s3])))
            bounds = [1]
            if n % 2 == 1 and n > 3:
                bounds.append(n - 2)
            if n % 2 == 0 and n > 4:
                bounds.append(n - 3)
            if n % 2 == 0 and n > 2:
                bounds.append(n - 1)
            for b in bounds:
                begins[direction_dim], ends[direction_dim] = b, b + 1

                def bfn(d, b=b):
                    if b >= 3:
                        if b + 3 < n:
                            quantize(d, _cub(data[d - s3], data[d - stride], data[d + stride], data[d + s3]))
                        elif b + 1 < n:
                            quantize(d, _q2(data[d - s3], data[d - stride], data[d + stride]))
                        else:
                            quantize(d, _lin1(data[d - s3], data[d - stride]))
                    else:
                        if b + 3 < n:
                            quantize(d, _q1(data[d - stride], data[d + stride], data[d + s3]))
                        elif b + 1 < n:
                            quantize(d, _lin(data[d - stride], data[d + stride]))
                        else:
                            quantize(d, data[d - stride])

                foreach(offset, begins, ends, strides, dim_offsets, bfn)

    def interpolation(begin, end, stride):
        dd = seqs[direction]
        s2 = 2 * stride
        if N == 1:
            interp_1d_old(begin[0], end[0], stride)
        elif N == 2:
            j = begin[dd[1]] + s2 if begin[dd[1]] else 0
            while j <= end[dd[1]]:
                bo = begin[dd[0]] * offs[dd[0]] + j * offs[dd[1]]
                interp_1d_old(bo, bo + (end[dd[0]] - begin[dd[0]]) * offs[dd[0]], stride * offs[dd[0]])
                j += s2
            i = begin[dd[0]] + stride if begin[dd[0]] else 0
            while i <= end[dd[0]]:
                bo = i * offs[dd[0]] + begin[dd[1]] * offs[dd[1]]
                interp_1d_old(bo, bo + (end[dd[1]] - begin[dd[1]]) * offs[dd[1]], stride * offs[dd[1]])
                i += stride
        else:
            strides = [0] * N
            bi, ei = list(begin), list(end)
            strides[dd[0]] = 1
            for i in range(1, N):
                bi[dd[i]] = begin[dd[i]] + s2 if begin[dd[i]] else 0
                strides[dd[i]] = s2
            interp_fastest(bi, ei, dd[0], strides, stride)
            for i in range(1, N):
                bi[dd[i]] = begin[dd[i]]
                bi[dd[i - 1]] = begin[dd[i - 1]] + stride if begin[dd[i - 1]] else 0
                strides[dd[i - 1]] = stride
                interp_fastest(bi, ei, dd[i], strides, stride)

    for level in range(L, 0, -1):
        if alpha >= 1:
            cur["eb"] = eb / min(alpha ** (level - 1), beta)
        stride = 1 << (level - 1)
        bsz = blocksize * stride
        for b in itertools.product(*[range(0, n, bsz) for n in dims]):
            end = [min(bi + bsz, n - 1) for bi, n in zip(b, dims)]
            interpolation(list(b), end, stride)
    assert np.all(codes >= 0), "SZ3 port left points unvisited"
    return codes.reshape(dims), data.reshape(dims)
