"""Entry point, executed by reticulate after loading the package's R closures."""

import difflib
import json
from hashlib import sha256
from pathlib import Path

import jax
import jaxlib
import numpy as np
from observe import observe
from public_calls import check_public, mutate_public
from test_trace import mutate
from test_observe import check_observations
from trace_ir import fingerprint, lower, programs, require
from translate import TRIPLE, VEC, decl, translate

import __main__ as r


def host(tree, names, index=None):
    if isinstance(tree, str):
        if tree in ("Y", "obsW"):
            require(index is not None, "missing host index")
            return ("y " if tree == "Y" else "obs ") + index
        return names[tree]
    op, args = tree["op"], tree["args"]
    if op == "length" and args == ["Y"]:
        return "(n : ℝ)"
    if op == "mean" and args == ["Y"]:
        return "(average y)"
    if op == "$" and args == ["fi", "a"]:
        return "a i"
    if op == "sum":
        return "(∑ i, " + host(args[0], names, "i") + ")"
    if op == "mean" and index is None:
        condition = host(args[0], names, "i")
        return f"(∑ i, if {condition} then (1 : ℝ) else 0) / (b : ℝ)"
    if op == "round":
        require(args in (["G2"], ["G3"]), "only exact integer counts can be rounded away")
        return host(args[0], names)
    vals = [host(a, names, index) for a in args]
    if op == ".fi_slope":
        return host(r.slope, dict(zip(("r", "m", "treated", "n0", "n1"), vals, strict=True)))
    if op == "(":
        return vals[0]
    if op == "abs":
        return f"|{vals[0]}|"
    require(op in ("+", "-", "*", "/", ">=") and len(vals) == 2, f"host expression {op}")
    return f"({vals[0]} {'≥' if op == '>=' else op} {vals[1]})"


def host_program():
    names = {"G1": "G.1", "G2": "G.2.1", "G3": "G.2.2", "n0": "n0", "n1": "n1"}
    body = ""
    for name, tree in r.bindings:
        require(name.isidentifier() and name not in names, "host binding")
        body += f"let {name} := {host(tree, names)}\n  "
        names[name] = name
    body += "(" + ",\n   ".join(host(t, names) for t in r.components) + ")"
    return [
        decl("components", "n", f"(G : {TRIPLE}) (y obs : {VEC}) (n0 n1 : ℝ)", TRIPLE, body),
        "def crossing (a slope theta : ℝ) : ℝ :=\n  "
        + host(r.crossing, {"a": "a", "slope": "slope", "tau_obs": "theta"}) + "\n",
        "def contrastQ (treated total n n1 : ℝ) : ℝ :=\n  "
        + host(r.contrast, {key: key for key in ("treated", "total", "n", "n1")}) + "\n",
        decl(
            "pValue", "b", "(a : Fin b → ℝ) (tauObs : ℝ)", "ℝ", host(r.pvalue, {"tau_obs": "tauObs", "a": "a i"})
        ),
    ]


def artifact(path, content):
    path = Path(path)
    if r.write_files:
        path.write_text(content)
    else:
        old = path.read_text()
        if old != content:
            diff = difflib.unified_diff(old.splitlines(), content.splitlines(), str(path), "live")
            raise ValueError("Stale evidence:\n" + "\n".join(diff)[:1800])


# batch, units, columns, treated. Cover singleton and coincident axes,
# unbalanced groups, both sides of the narrow/GEMM transition and a wide case.
SHAPES = [
    (3, 7, 4, 2),
    (2, 5, 67, 3),
    (1, 2, 1, 1),
    (4, 4, 4, 2),
    (2, 9, 64, 1),
    (5, 8, 65, 7),
    (1, 5, 65, 3),
    (7, 100, 128, 43),
]


def export():
    require(not jax.config.jax_enable_x64 and jax.default_backend() == "cpu", "package CPU mode")
    definitions, traces = {}, {}
    for shape in SHAPES:
        refs, data = {}, {}
        for name, args in programs(*shape):
            graph = jax.make_jaxpr(r.kernels[name])(*args)
            data.setdefault(name, []).append(fingerprint(graph))
            result = translate(name, *lower(graph), refs)
            if result:
                key = result.split()[1]
                require(
                    definitions.setdefault(key, result) == result,
                    f"{name}: inconsistent lift {shape} {definitions.get(key)} {result}",
                )
        traces[",".join(map(str, shape))] = data
    host_hashes = {name: sha256(body.encode()).hexdigest() for name, body in r.host_code.items()}
    live = check_public(r.kernels, definitions, refs)
    print(f"Checked {len(live)} distinct public dispatch signatures and graphs.")
    manifest = {
        "public": live,
        "host": host_hashes,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "numpy": np.__version__,
        "x64": False,
        "traces": traces,
    }
    content = (
        """-- Generated from R closures by jax_bridge/run.R and export.py.
-- Each definition projects a live output at arbitrary free indices.
module

public import FastRR.Core

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR.Jax

"""
        + "\n".join([*definitions.values(), *host_program()])
        + "\nend FastRR.Jax\n"
    )
    artifact("FastRR/Generated.lean", content)
    artifact("jax_bridge/traces.json", json.dumps(manifest, indent=2) + "\n")
    count = sum(len(v) for shape in traces.values() for v in shape.values())
    print(f"Checked {count} Jaxprs across {len(traces)} shapes and {len(r.kernels)} R/JAX kernels.")


export()
mutate_public()
mutate(r.kernels)
check_observations(r.kernels)
observe(r.kernels, r.write_files)
