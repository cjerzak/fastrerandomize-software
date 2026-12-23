"""Flatten JIT calls and retain typed, ordered operands of the live R/JAX kernels."""

import json
from dataclasses import dataclass
from hashlib import sha256

import jax
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(eq=False)
class Node:
    op: str
    shape: tuple
    dtype: str
    args: tuple
    params: dict
    slot: int = 0

    def match(self, op, *args, slot=0, **params):
        require(
            self.op == op and self.slot == slot, f"expected {op}:{slot}, got {self.op}:{self.slot}"
        )
        if args:
            require(self.args == args, f"{op}: incorrect data dependencies")
        for key, value in params.items():
            require(self.params[key] == value, f"{op}: unexpected {key}")
        return self

    def literal(self, value):
        self.match("literal", value=value)

    def normalized_index(self, src, bound):
        """JAX normalizes negative indices with where(x < 0, x + size, x)."""
        self.match("select_n")
        cond, pos, neg = self.args
        cond.match("lt", src, cond.args[1])
        cond.args[1].literal(0)
        neg.match("add", src, neg.args[1])
        neg.args[1].literal(bound)
        require(pos is src, "gather/scatter positive index changed")


def lower(closed, inputs=None):
    graph = closed.jaxpr
    require(
        not graph.constvars and not closed.consts and not graph.effects, "captured values/effects"
    )
    if inputs is None:
        inputs = [
            Node("arg", x.aval.shape, str(x.aval.dtype), (), {}, i)
            for i, x in enumerate(graph.invars)
        ]
    env = dict(zip(graph.invars, inputs, strict=True))

    def read(x):
        if hasattr(x, "val"):
            v = np.asarray(x.val, dtype=x.aval.dtype)
            require(v.ndim == 0, "non-scalar literal")
            return Node(
                "literal", (), str(v.dtype), (), {"value": v.item(), "bits": v.tobytes().hex()}
            )
        return env[x]

    for eq in graph.eqns:
        name = eq.primitive.name
        params = eq.params
        args = tuple(map(read, eq.invars))
        if name == "jit":
            _, result = lower(params["jaxpr"], args)
        else:
            result = [
                Node(name, var.aval.shape, str(var.aval.dtype), args, params, i)
                for i, var in enumerate(eq.outvars)
            ]
        for var, node in zip(eq.outvars, result, strict=True):
            require(
                (node.shape, node.dtype) == (var.aval.shape, str(var.aval.dtype)), "JIT output type"
            )
            env[var] = node
    return inputs, tuple(map(read, graph.outvars))


def fingerprint(graph):
    """The full printed Jaxpr includes nested JIT/scan bodies and parameters.
    Also retain literal bits, weak types and explicit input/output references."""
    records = []

    def visit(g):
        ids = {var: i for i, var in enumerate(g.invars)}

        def ref(v):
            a = v.aval
            key = np.asarray(v.val, dtype=a.dtype).tobytes().hex() if hasattr(v, "val") else ids[v]
            return [key, list(map(int, a.shape)), str(a.dtype), bool(a.weak_type)]

        records.append(["in", list(map(ref, g.invars))])
        for eq in g.eqns:
            for x in eq.outvars:
                ids[x] = len(ids)
            records.append([eq.primitive.name, list(map(ref, eq.invars)), list(map(ref, eq.outvars))])
            for x in eq.params.values():
                if hasattr(x, "jaxpr"):
                    visit(x.jaxpr)
                elif hasattr(x, "eqns"):
                    visit(x)
        records.append(["out", list(map(ref, g.outvars))])

    visit(graph.jaxpr)
    raw = graph.jaxpr.pretty_print(source_info=False) + json.dumps(records)
    return sha256(raw.encode()).hexdigest()


def check_take(x, axis, size):
    data, index = x.args
    dims = x.params["dimension_numbers"]
    expected = ((0,), (1,), (1,), (), ()) if axis == 1 else ((), (0,), (0,), (), ())
    slices = (data.shape[0], 1) if axis == 1 else (1,)
    x.match("gather", slice_sizes=slices)
    require(tuple(dims) == expected and data.shape[axis] == size, "gather axes")
    index.match("broadcast_in_dim", broadcast_dimensions=tuple(range(len(index.args[0].shape))))
    (normalized,) = index.args
    src = normalized.args[1]
    normalized.normalized_index(src, size)
    return data, src


def check_scatter(inputs, out):
    indices, base = inputs
    init, coords, updates = out.match("scatter-add", update_consts=()).args
    require(tuple(out.params["dimension_numbers"]) == ((), (1,), (1,), (0,), (0,)), "scatter axes")
    init.match("broadcast_in_dim", base, broadcast_dimensions=(1,))
    coords.match("broadcast_in_dim", broadcast_dimensions=(0, 1))
    (tr,) = coords.args
    tr.match("transpose", permutation=(1, 0))
    tr.args[0].normalized_index(indices, base.shape[0])
    updates.match("broadcast_in_dim", broadcast_dimensions=(1,))
    updates.args[0].match("broadcast_in_dim", broadcast_dimensions=()).args[0].literal(1)
    f = out.params["update_jaxpr"]
    (eq,) = f.eqns
    require(
        eq.primitive.name == "add"
        and tuple(eq.invars) == tuple(f.invars)
        and tuple(eq.outvars) == tuple(f.outvars),
        "scatter combiner",
    )
    require(out.dtype == indices.dtype == base.dtype == "int32", "scatter precision")
    # A single column of nonnegative, in-bounds indices. The caller supplies zero base.
    return "(∑ j : Fin t, if idx j = i then (1 : ℝ) else 0)"


def check_sort(scores, order, values):
    order.match("sort", slot=1, dimension=0, is_stable=True, num_keys=1)
    keys, ids = order.args
    ids.match("iota", dimension=0)
    require(keys is scores and ids.dtype == "int32", "sort keys/payload")
    require(check_take(values, 0, scores.shape[0]) == (scores, order), "sorted score gather")


def check_permutation(w, keys, base):
    # Conditional on the shuffle's random words. Each stable sort reorders
    # a whole int32 row. The random word generator remains opaque.
    require(w.dtype == "int32" and w.op == "sort", "permutation result")
    while w.op == "sort":
        bits, w = w.match("sort", slot=1, dimension=1, num_keys=1, is_stable=True).args
        bits.match("random_bits", bit_width=32, shape=base.shape)
        require(bits.shape == w.shape, "permutation payload")
        part = bits.args[0]
        part.match("unstack", slot=1, axis=1)
        part.args[0].match("random_split", shape=(2,))
        source = part.args[0].args[0]
        while source.op == "unstack":
            source.match("unstack", axis=1)
            source = source.args[0].match("random_split", shape=(2,)).args[0]
        source.match("random_wrap", keys)
    w.match("broadcast_in_dim", base, broadcast_dimensions=(1,))


def array(*shape, dtype="float32"):
    return jax.ShapeDtypeStruct(shape, np.dtype(dtype))


def programs(b, n, p, t):
    def ints(*s):
        return array(*s, dtype="int32")

    def uint(*s):
        return array(*s, dtype="uint32")

    a, x, y, f = array(b, p), array(n, p), array(n), array()
    yield "InsertOnesVectorized", (ints(t, b), ints(n))
    yield "InvalidRows", (ints(b, n), ints())
    for dtype in ("int8", "uint16", "float32", "int32"):
        w = array(b, n, dtype=dtype)
        yield "WhitenedT2Jit", (x, w, f, f)
        yield "CandidateMoments", (w, y, y)
        yield "IsBinary", (w,)
    yield "W_VectorizedFastDiffInMeans", (y, array(b, n), f, f)
    yield "PairwiseSqEuclidGemm", (a, x, ints(b), array(dtype="bool"))
    for name in ("SqEuclidean", "Euclidean", "Manhattan", "Chebyshev", "Cosine"):
        yield "Pairwise" + name, (a, x)
    yield "PairwiseMinkowski", (a, x, f)
    yield "PairwiseWeightedMinkowski", (a, x, array(p), f)
    yield "PairwiseMahalanobisFull", (a, x, array(p, p))
    yield "PairwiseMahalanobisDiag", (a, x, array(p))
    yield "SortBalance", (array(b),)
    yield "CounterKeysJit", (uint(2), ints(b))
    yield "MCRegenerate", (uint(b, 2), ints(n), ints())
    shared = ([x], ints(n), f, f, ints(), uint())
    yield "BatchScore", (uint(b, 2), uint(b), *shared)
    yield "CounterScore", (uint(2), uint(b), uint(), *shared)
    yield "FusedScore", (uint(2), uint(b), uint(4), *shared)
