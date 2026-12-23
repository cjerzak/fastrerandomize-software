"""A complete JIT result must never hide a truncated eager result."""
import jax
from observe import obligations
from trace_ir import require


def check_truncation(kernels):
    def truncate(*args):
        out = kernels["PairwiseManhattan"](*args)
        return out[:1] if jax.config.jax_disable_jit else out

    try:
        obligations({**kernels, "PairwiseManhattan": truncate})
    except ValueError as err:
        require("PairwiseManhattan" in str(err) and "shape" in str(err), str(err))
    else:
        raise ValueError("Accepted a truncated eager PairwiseManhattan result")
