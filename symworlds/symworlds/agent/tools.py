"""Adapters from JSON function calls to the budgeted lab."""
from copy import deepcopy

import jsonschema
import numpy as np

from ..asf import asf_test
from .protocol import SCHEMAS


def json_values(value):
    if isinstance(value, np.ndarray):
        return np.where(np.isfinite(value), np.round(value, decimals=4), None).tolist()
    return value


def experiment(lab, name, args, setup):
    if name != "observe" and not (name == "asf_test" and setup == "falsify_tool"):
        raise ValueError("Unavailable experiment")
    jsonschema.validate(args, SCHEMAS[name])
    for key in ("states0", "times", "angle"):
        if key in args and not np.isfinite(args[key]).all():
            raise ValueError("Expected finite numbers")
    used, length = lab.calls_used, len(lab.log)
    rng = deepcopy(lab.rng.bit_generator.state)
    try:
        if name == "observe":
            return {"observations": json_values(lab.observe(**args))}
        return {k: json_values(v) for k, v in asf_test(lab, **args).items()}
    except Exception:
        lab.calls_used = used
        lab.rng.bit_generator.state = rng
        del lab.log[length:]
        raise
