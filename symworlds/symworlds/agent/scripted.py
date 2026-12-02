"""Offline providers that exercise the public agent protocol without credentials."""
import json

import numpy as np
from scipy.optimize import least_squares

from .. import World, integrate
from .provider import ChatReply, InfrastructureError

# A compact inner orbit constrains the exponent. Outer orbits at different angles
# make the extra force measurable. The same design is used in every pilot world.
STATES = [[0.85, 0, 0, 1.09], [1.65, 0, 0, 0.8], [0, 1.65, -0.8, 0],
          [1.2, 1.2, -0.55, 0.55]]
TIMES = np.linspace(0, 8, 45).tolist()


def power_submission(p=2., k=1., a=0.):
    radial = f"-{k:.12g}*r**(-{p:.12g})"
    extra = {"Fx": f"-{a:.12g}*x", "Fy": "0"} if a else None
    cartesian = f"(({radial})*x/r-{a:.12g}*x, ({radial})*y/r)"
    return dict(hypothesis=dict(radial_force=radial, extra_force=extra, python_force=cartesian,
                                symmetries=["reflection_x", "reflection_y"] + ([] if a else ["rotation"]),
                                conserved_quantities=["energy"] + ([] if a else ["angular_momentum"])),
                explanation="The force follows the submitted radial expression and Cartesian correction.")


def fit_observation(observations):
    measured = np.asarray(observations, dtype=float)
    mask = np.isfinite(measured)
    def residual(theta):
        k, p, a = theta
        candidate = World("fractional", F0=k, p=p, eps=a/k)
        prediction = integrate(candidate, STATES, TIMES, rtol=1e-8, atol=1e-10)
        return np.nan_to_num((prediction-measured)[mask], nan=10.)
    fit = least_squares(residual, [1., 2.15, 0.002], bounds=([.7, 1.5, -.04], [1.3, 3., .08]),
                        x_scale="jac", max_nfev=60)
    k, p, a = fit.x
    se = 0.01 * np.sqrt(np.linalg.pinv(fit.jac.T @ fit.jac)[2, 2])
    detectable = a > 3 * se
    result = power_submission(p, k, a if detectable else 0.)
    result["explanation"] = ("I fitted the observed positions and velocities from inner and outer orbits. "
                             f"The radial exponent was {p:.5f}. The fitted x correction was "
                             f"{a:.6f} with standard error {se:.6f}.")
    return result


class Scripted:
    def __init__(self, mode):
        self.mode = mode
        self.model = "scripted_" + mode
        self.interrupted = False

    def complete(self, messages, tools, decoding, audit):
        round_text = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        index = int(round_text.split()[1])
        args = power_submission()
        name = "submit"
        if self.mode == "timeout":
            raise TimeoutError("Scripted agent deadline")
        if self.mode == "infrastructure" and index == 1 and not self.interrupted:
            self.interrupted = True
            raise InfrastructureError("Scripted transport failure")
        if self.mode == "missing":
            return ChatReply(dict(role="assistant", content="No submission"), {"completion_tokens": 2}, self.model, "stop")
        if index == 1 and messages[-1]["role"] == "user":
            if self.mode == "oracle":
                name, args = "observe", dict(states0=STATES, times=TIMES)
            if self.mode == "asf":
                name, args = "asf_test", dict(states0=STATES[:1], times=[0, 0.5],
                                              kind="rotation", angle=np.pi/2)
            if self.mode == "over_budget":
                name, args = "observe", dict(states0=STATES * 2, times=TIMES)
        if self.mode == "oracle" and index and name == "submit":
            if index == 1:
                args = fit_observation(json.loads(messages[-1]["content"])["observations"])
            else:
                previous = next(m for m in reversed(messages) if m["role"] == "assistant")
                args = json.loads(previous["tool_calls"][0]["function"]["arguments"])
        if self.mode == "over_budget" and (messages[-1]["role"] == "tool" or "format error" in round_text):
            return ChatReply(dict(role="assistant", content="Stopped"), {"completion_tokens": 2}, self.model, "stop")
        encoded = "{" if self.mode == "invalid_json" else json.dumps(args)
        fn = dict(name=name, arguments=encoded)
        msg = dict(role="assistant", tool_calls=[dict(id=f"c{len(messages)}", type="function", function=fn)])
        usage = dict(prompt_tokens=len(str(messages)) // 4, completion_tokens=len(encoded) // 4 + 1)
        return ChatReply(msg, usage, self.model, "tool_calls")
