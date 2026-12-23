"""Real interpretation of a restricted, typed Jaxpr at an arbitrary output index."""

from trace_ir import (
    check_permutation,
    check_scatter,
    check_sort,
    check_take,
    lower,
    require,
)

ROW, COL = "@row", "@col"
REAL = "ℝ"
VEC = "Fin n → ℝ"
FEAT = "Fin p → ℝ"
MATRIX = "Fin n → Fin p → ℝ"
TRIPLE = "ℝ × ℝ × ℝ"
BINARY = {
    "add": "+",
    "mul": "*",
    "sub": "-",
    "div": "/",
    "eq": "=",
    "ne": "≠",
    "or": "∨",
    "and": "∧",
    "lt": "<",
}


def numeral(value):
    n, d = value.as_integer_ratio()
    if d != 1:
        return f"({n} / {d})"
    return f"({n})" if n < 0 else str(n)


class Project:
    """Follow producer edges backwards, transporting indices through each operation."""

    def __init__(self, names, highest=False):
        self.names = names
        self.highest = highest

    def at(self, x, idx, depth=0, column=None):
        require(len(idx) == len(x.shape), f"{x.op} rank mismatch {idx} {x.shape}")
        if x in self.names:
            name, *fixed = self.names[x].split()
            require(tuple(fixed) == idx[: len(fixed)], f"wrong free axes for {name}: {idx}")
            return " ".join([name, *idx[len(fixed) :]])
        op, args, p = x.op, x.args, x.params
        if op == "literal":
            return numeral(p["value"])
        if op == "iota":
            require(idx == (COL,) and p["dimension"] == 0, "iota axis")
            return "colId"
        if op == "convert_element_type":
            require(
                x.dtype == "float32" and args[0].dtype in ("float32", "int8", "int32", "uint16"),
                "unexpected cast",
            )
            return self.at(args[0], idx, depth, column)
        if op == "broadcast_in_dim":
            return self.at(args[0], tuple(idx[i] for i in p["broadcast_dimensions"]), depth, column)
        if op == "transpose":
            perm = p["permutation"]
            return self.at(args[0], tuple(idx[perm.index(i)] for i in range(len(idx))), depth, column)
        if op == "gather":
            src, key = check_take(x, 1, args[0].shape[1])
            require(column is not None, "unbound feature")
            j, symbol = column
            key.literal(j)
            return self.at(src, (*idx, symbol), depth)
        if op == "stack":
            axis = p["axis"]
            sub = idx[:axis] + idx[axis + 1 :]
            if isinstance(idx[axis], int):
                return self.at(args[idx[axis]], sub, depth)
            # NarrowProduct unrolls all columns. Lift only if every input
            # has the same expression with its own literal column number.
            bodies = {self.at(a, sub, depth, (j, idx[axis])) for j, a in enumerate(args)}
            require(len(bodies) == 1, "nonuniform stack")
            return bodies.pop()
        if op == "dot_general":
            dims = (((len(args[0].shape) - 1,), (0,)), ((), ()))
            x.match(op, dimension_numbers=dims)
            require(str(p["preferred_element_type"]) == "float32", "dot result type")
            expected = ("HIGHEST", "HIGHEST") if self.highest else ()
            require(tuple(v.name for v in p["precision"] or ()) == expected, "dot precision")
            require(len(args[1].shape) == 2, "right operand rank")
            k = "ijk"[depth]
            left = self.at(args[0], (*idx[:-1], k), depth + 1)
            right = self.at(args[1], (k, idx[-1]), depth + 1)
            return f"(∑ {k}, ({left} * {right}))"
        if op in ("reduce_sum", "reduce_and", "reduce_max"):
            axes = p["axes"]
            symbols = "ijk"[depth : depth + len(axes)]
            free = iter(idx)
            full = tuple(
                symbols[axes.index(d)] if d in axes else next(free) for d in range(len(args[0].shape))
            )
            body = self.at(args[0], full, depth + len(axes), column)
            if op == "reduce_and":
                return f"(∀ {' '.join(symbols)}, {body})"
            require(len(axes) == 1, "reduction rank")
            if op == "reduce_max":
                return f"(Finset.univ.sup' Finset.univ_nonempty (fun {symbols} => {body}))"
            return f"(∑ {symbols}, {body})"
        require(
            op in {*BINARY, "square", "abs", "sqrt", "not", "max", "min", "pow", "select_n"},
            f"unhandled {op}",
        )
        values = [self.at(a, idx if a.shape else (), depth, column) for a in args]
        if op in BINARY:
            return f"({values[0]} {BINARY[op]} {values[1]})"
        if op == "square":
            return f"({values[0]} ^ 2)"
        if op == "abs":
            return f"|{values[0]}|"
        if op == "not":
            return f"(¬ {values[0]})"
        if op == "sqrt":
            return f"(Real.sqrt {values[0]})"
        if op == "select_n":
            pred, no, yes = values
            return f"(if {pred} then {yes} else {no})"
        fn = "Real.rpow" if op == "pow" else op
        return f"({fn} ({values[0]}) ({values[1]}))"


def bind(inputs, names, highest=False):
    return Project(dict(zip(inputs, names, strict=True)), highest)


def decl(name, dims, args, result, body):
    return f"def {name} {{{dims} : ℕ}} {args} : {result} :=\n  {body}\n"


def score(inputs, out):
    proj = bind(inputs, ["X", "w @row", "n0", "n1"], True)
    return proj.at(out, (ROW,))


def validation(w, count, out):
    return bind([w, count], ["w @row", "n1"]).at(out, (ROW,))


def bad_count(out, valid=None):
    (cast,) = out.match("reduce_sum", axes=(0,)).args
    (bad,) = cast.match("convert_element_type").args
    require(cast.dtype == "int32" and bad.dtype == "bool", "bad-row indicator")
    if valid is not None:
        bad.match("and", valid, bad.args[1])
        bad = bad.args[1]
    return bad


def checked_rows(invalid):
    # The count check and the binary predicate must use this same row.
    ne = invalid.match("or").args[1].match("ne")
    return ne.args[0].match("reduce_sum", axes=(1,)).args[0]


def mc_body(keys, idx, x, base, n0, n1, count, limit, outputs, refs):
    values, failures = outputs
    valid, pad, raw = values.match("select_n").args
    valid.match("lt", idx, limit)
    pad.match("broadcast_in_dim", broadcast_dimensions=()).args[0].match("convert_element_type").args[
        0
    ].literal(float("inf"))
    invalid = bad_count(failures, valid)
    w = checked_rows(invalid)
    check_permutation(w, keys, base)
    require(validation(w, count, invalid) == refs["invalid"], "MC validation changed")
    require(score([x, w, n0, n1], raw) == refs["balance"], "MC balance changed")
    cond = bind([idx, limit], ["draw @row", "limit"]).at(valid, (ROW,))
    return f"(if {cond} then (s : WithTop ℝ) else ⊤)"


def check_fused(inputs, outputs, refs):
    key, lanes, starts, x, base, n0, n1, count, limit = inputs
    order, values, failures = outputs
    flat = order.args[0]
    check_sort(flat, order, values)
    (scan,) = flat.match("reshape", dimensions=None, new_sizes=(4 * lanes.shape[0],)).args
    (bad,) = failures.match("reduce_sum", axes=(0,)).args
    scan.match("scan", reverse=False, length=4)
    bad.match("scan", *scan.args, slot=1)
    require(scan.params is bad.params and scan.args[-1] is starts, "scan outputs")
    body, outputs = lower(scan.params["jaxpr"])
    env = dict(zip(scan.args, body, strict=True))
    return check_counter([env[v] for v in inputs], outputs, refs)


def check_counter(inputs, outputs, refs):
    key, lanes, start, *shared = inputs
    valid = outputs[0].match("select_n").args[0]
    idx = valid.match("lt").args[0].match("add", lanes, start)
    w = checked_rows(bad_count(outputs[1], valid))
    bits = w.match("sort", slot=1).args[0].match("random_bits")
    half = bits.args[0].match("unstack", slot=1)
    seed = half.args[0].match("random_split").args[0]
    k = seed.match("random_wrap").args[0]
    check_key_words(k, key, idx)
    return mc_body(k, idx, *shared, outputs, refs)


def check_key_words(k, key, idx):
    lo, hi = k.match("stack", axis=1).args
    lo.match("threefry2x32")
    hi.match("threefry2x32", *lo.args, slot=1)
    for i, word in enumerate(lo.args[:2]):
        (take,) = word.match("broadcast_in_dim", broadcast_dimensions=()).args
        data, j = check_take(take, 0, 2)
        require(data is key, "key input")
        j.literal(i)
    lo.args[2].match("broadcast_in_dim", broadcast_dimensions=()).args[0].literal(0)
    require(lo.args[3] is idx, "per-draw index")


def translate(name, inputs, outputs, refs):
    out = outputs[0]
    if name == "WhitenedT2Jit":
        body = score(inputs, out)
        refs["balance"] = body
        return decl("balance", "n p", f"(X : {MATRIX}) (w : {VEC}) (n0 n1 : ℝ)", REAL, body)
    if name == "CandidateMoments":
        require(out.shape[1] == 3 and out.op == "stack" and out.params["axis"] == 1, "moments stack")
        proj = bind(inputs, ["w @row", "yc", "obs"])
        body = ",\n   ".join(proj.at(out, (ROW, i)) for i in range(3))
        return decl("moments", "n", f"(w yc obs : {VEC})", TRIPLE, f"({body})")
    if name == "W_VectorizedFastDiffInMeans":
        proj = bind(inputs, ["y", "w @row", "n0", "n1"])
        return decl("difference", "n", f"(y w : {VEC}) (n0 n1 : ℝ)", REAL, proj.at(out, (ROW,)))
    if name == "IsBinary":
        body = bind(inputs, ["W"]).at(out, ())
        return decl("isBinary", "b n", "(W : Fin b → Fin n → ℝ)", "Prop", body)
    if name == "InvalidRows":
        body = validation(*inputs, out)
        refs["invalid"] = body
        return decl("invalid", "n", f"(w : {VEC}) (n1 : ℝ)", "Prop", body)
    if name == "InsertOnesVectorized":
        return decl(
            "insert", "n t", "(idx : Fin t → Fin n) (i : Fin n)", REAL, check_scatter(inputs, out)
        )
    if name == "SortBalance":
        check_sort(inputs[0], *outputs)
        return decl(
            "sortBalance",
            "d",
            "(s : Fin d → WithTop ℝ) (i : Fin d)",
            "Fin d × WithTop ℝ",
            "(stableOrder s i, s (stableOrder s i))",
        )
    if name == "CounterKeysJit":
        key, indices = inputs
        cast = out.match("stack", axis=1).args[0].match("threefry2x32").args[3]
        cast.match("convert_element_type", indices)
        require(indices.dtype == "int32" and cast.dtype == "uint32", "retained draw index")
        check_key_words(out, key, cast)
        return None
    if name == "MCRegenerate":
        (w,) = out.match("convert_element_type").args
        require(out.dtype == "int8", "regenerated dtype")
        check_permutation(w, *inputs[:2])
        require(
            validation(w, inputs[2], bad_count(outputs[1])) == refs["invalid"], "regen validation"
        )
        return None
    if name in ("BatchScore", "CounterScore", "FusedScore"):
        if name == "BatchScore":
            body = mc_body(*inputs, outputs, refs)
        elif name == "CounterScore":
            body = check_counter(inputs, outputs, refs)
        else:
            body = check_fused(inputs, outputs, refs)
        return f"def padded (draw limit : ℕ) (s : ℝ) : WithTop ℝ :=\n  {body}\n"
    require(name.startswith("Pairwise"), name)
    op = name.removeprefix("Pairwise")
    extra, params = {
        "SqEuclidGemm": (["rowId @row", "zeroSelf"], " (rowId colId : ℕ) (zeroSelf : Prop)"),
        "Minkowski": (["q"], " (q : ℝ)"),
        "WeightedMinkowski": (["v", "q"], f" (v : {FEAT}) (q : ℝ)"),
        "MahalanobisFull": (["C"], " (C : Fin p → Fin p → ℝ)"),
        "MahalanobisDiag": (["v"], f" (v : {FEAT})"),
    }.get(op, ([], ""))
    proj = bind(inputs, ["a @row", "b @col", *extra], op == "SqEuclidGemm")
    prefix = "[NeZero p] " if op == "Chebyshev" else ""
    return decl(
        op[0].lower() + op[1:],
        "p",
        prefix + f"(a b : {FEAT})" + params,
        REAL,
        proj.at(out, (ROW, COL)),
    )
