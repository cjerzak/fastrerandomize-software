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


def check_observations(kernels):
    from observe import EXPECTED, validate

    check_truncation(kernels)
    rows = [(key, str(key[1:]), 0) for key in sorted(EXPECTED)]
    validate(rows)
    for altered in (rows[:-1], rows + rows[:1], [r for r in rows if not r[0][0]]):
        try:
            validate(altered)
        except ValueError as err:
            require("duplicate" in str(err) or "incomplete" in str(err), str(err))
        else:
            raise ValueError("Accepted corrupt CPU coverage")
    key, target, _ = rows[-1]
    changed = rows[:-1] + [(key, target, 0x7F800000)]
    require(validate(changed)[key[1], target] == {0, 0x7F800000}, "lost changed live word")
    print("Rejected truncation, duplicate, dropped coordinate and missing mode. Retained changed word.")
