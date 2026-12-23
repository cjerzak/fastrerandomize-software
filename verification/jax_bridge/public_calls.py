"""Record public R dispatch without modifying the inputs seen by JAX."""
import json
import jax
from trace_ir import fingerprint, lower, programs, require
from translate import translate

calls = {}


def signature(tree):
    leaves, structure = jax.tree.flatten(tree)
    return [str(structure), [[list(x.shape), str(x.dtype), bool(x.weak_type)]
                             for x in map(jax.typeof, leaves)]]


def watch(name, kernel):
    def record(*args):
        result = kernel(*args)
        # Nested JIT calls belong to the outer Jaxpr. Record concrete public
        # calls only, retaining pytrees, including the MC design list.
        if not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(args)):
            key = (name, json.dumps(signature(args)))
            calls.setdefault(key, (args, signature(result)))
            require(calls[key][1] == signature(result), f"{name}: inconsistent public outputs")
        return result

    return record


def dimensions(name, args):
    b, n, p, t = 1, 2, 1, 1
    if name.startswith("Pairwise"):
        (b, p), (n, _) = args[0].shape, args[1].shape
    elif name == "InsertOnesVectorized":
        t, b = args[0].shape
        n, = args[1].shape
    elif name in ("IsBinary", "InvalidRows", "CandidateMoments"):
        b, n = args[0].shape
    elif name == "WhitenedT2Jit":
        n, p = args[0].shape
        b = args[1].shape[0]
    elif name == "CounterKeysJit":
        b, = args[1].shape
    elif name == "MCRegenerate":
        b, n = args[0].shape[0], args[1].shape[0]
    elif name in ("FusedScore", "CounterScore", "BatchScore"):
        b = args[1].shape[0]
        n, p = args[-6][0].shape
    elif name == "SortBalance":
        b, = args[0].shape
    else:
        raise ValueError(f"Unspecified public dispatch for {name}")
    return b, n, p, t


def check_signature(name, args):
    dims = dimensions(name, args)
    candidates = [spec for key, spec in programs(*dims) if key == name]
    require(any(signature(args) == signature(spec) for spec in candidates),
            f"{name}: unsupported public signature {signature(args)}")
    return dims


def check_public(kernels, definitions, refs):
    required = {"InsertOnesVectorized", "InvalidRows", "WhitenedT2Jit", "CandidateMoments",
                "IsBinary", "CounterScore", "BatchScore", "FusedScore", "MCRegenerate",
                "SortBalance", "CounterKeysJit", "PairwiseSqEuclidGemm", "PairwiseWeightedMinkowski",
                "PairwiseManhattan", "PairwiseChebyshev", "PairwiseCosine",
                "PairwiseMinkowski", "PairwiseMahalanobisFull"}
    missing = required - {name for name, _ in calls}
    require(not missing, f"Missing public paths {missing}")
    manifest = []
    for (name, _), (args, output) in sorted(calls.items()):
        dims = check_signature(name, args)
        graph, result = jax.make_jaxpr(kernels[name], return_shape=True)(*args)
        require(signature(result) == output, f"{name}: output signature")
        text = translate(name, *lower(graph), refs.copy())
        if text:
            require(text == definitions[text.split()[1]], f"{name}: dispatch-specific computation")
        manifest.append(dict(kernel=name, dimensions=dims, inputs=signature(args), outputs=output,
                             graph=fingerprint(graph)))
    return manifest


def mutate_public():
    # Recreate the original signature gaps and a changed retained-index cast.
    for name, index, replacement in [
        ("PairwiseWeightedMinkowski", 2, jax.numpy.float32(2)),
        ("InvalidRows", 1, 2),
        ("CounterKeysJit", 1, None),
    ]:
        args = next(args for (key, _), (args, _) in calls.items() if key == name)
        altered = list(args)
        altered[index] = (args[index].astype(jax.numpy.uint32)
                          if replacement is None else replacement)
        try:
            check_signature(name, tuple(altered))
        except ValueError as exc:
            require("unsupported public signature" in str(exc), str(exc))
        else:
            raise ValueError(f"{name}: accepted invalid scalar type or rank")
    print("Rejected three planted public signature changes.")
