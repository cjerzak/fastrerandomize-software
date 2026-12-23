"""Negative tests on lowered copies of real package traces, never on R code."""

import jax
from trace_ir import lower, programs, require
from translate import translate


def walk(x):
    seen, todo = set(), [x]
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            yield node
            todo.extend(node.args)


def mutate(kernels):
    tests = 0

    def change(program, primitive, edit, width=3):
        nonlocal tests
        cases = dict(programs(4, 7, width, 2))
        refs = {}
        if program in {"BatchScore", "FusedScore", "CounterScore", "MCRegenerate"}:
            for name in ("InvalidRows", "WhitenedT2Jit"):
                translate(name, *lower(jax.make_jaxpr(kernels[name])(*cases[name])), refs)
        inputs, outputs = lower(jax.make_jaxpr(kernels[program])(*cases[program]))
        expected = translate(program, inputs, outputs, refs)
        node = next(x for x in walk(outputs[0]) if x.op == primitive)
        node.params = node.params.copy()
        edit(node)
        try:
            actual = translate(program, inputs, outputs, refs)
        except ValueError:
            pass
        else:
            require(actual != expected, f"{program}: undetected change to {primitive}")
        tests += 1

    def swap(x):
        x.args = (x.args[1], x.args[0], *x.args[2:])

    change("WhitenedT2Jit", "sub", swap)
    change("WhitenedT2Jit", "stack", swap)
    change("WhitenedT2Jit", "dot_general", lambda x: x.params.update(precision=None), 65)
    change(
        "WhitenedT2Jit",
        "dot_general",
        lambda x: x.params.update(dimension_numbers=(((0,), (0,)), ((), ()))),
        65,
    )
    change("CandidateMoments", "stack", swap)
    change(
        "PairwiseSqEuclidGemm", "select_n", lambda x: setattr(x, "args", (x.args[0], *x.args[:0:-1]))
    )
    change("PairwiseSqEuclidGemm", "dot_general", lambda x: x.params.update(precision=None))
    change("SortBalance", "sort", lambda x: x.params.update(is_stable=False))
    change("InsertOnesVectorized", "transpose", lambda x: x.params.update(permutation=(0, 1)))
    change("BatchScore", "select_n", swap)
    change("FusedScore", "scan", lambda x: x.params.update(reverse=True))
    change("CounterScore", "threefry2x32", swap)
    change("CounterKeysJit", "threefry2x32", swap)
    change("MCRegenerate", "sort", lambda x: x.params.update(dimension=0))
    change("IsBinary", "or", lambda x: setattr(x, "op", "and"))
    change("InvalidRows", "ne", lambda x: setattr(x, "op", "eq"))
    change("PairwiseManhattan", "abs", lambda x: setattr(x, "op", "unsupported"))
    print(f"Rejected or distinguished {tests} mutated graphs.")
