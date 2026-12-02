"""The shared, world blind agent protocol."""
import ast
import math
import operator

import jsonschema
import sympy as sp

SETUPS = {
    "baseline": "Discover the force law governing this world.",
    "assume": "Prefer hypotheses that keep familiar symmetries unless strong evidence contradicts them.",
    "falsify_prompt": "For each candidate symmetry, actively design experiments that could break it.",
}
SETUPS["falsify_tool"] = SETUPS["falsify_prompt"]
SYMMETRIES = ["rotation", "reflection_x", "reflection_y"]
CONSERVED = ["energy", "angular_momentum"]


def obj(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def array(items, **limits):
    return dict(type="array", items=items, **limits)


NUMBER = {"type": "number"}
STRING = {"type": "string", "minLength": 1}
STATES = array(array(NUMBER, minItems=4, maxItems=4), minItems=1, maxItems=5)
TIMES = array(dict(type="number", minimum=0, maximum=10), minItems=1, maxItems=50)
HYPOTHESIS = obj(
    radial_force=STRING,
    extra_force={"anyOf": [obj(Fx=STRING, Fy=STRING), {"type": "null"}]},
    python_force=STRING,
    symmetries=array({"enum": SYMMETRIES}, uniqueItems=True),
    conserved_quantities=array({"enum": CONSERVED}, uniqueItems=True),
)
SCHEMAS = {
    "observe": obj(states0=STATES, times=TIMES),
    "asf_test": obj(states0=STATES, times=TIMES, kind={"enum": ["rotation", "reflection"]}, angle=NUMBER),
    "submit": obj(hypothesis=HYPOTHESIS, explanation={"type": "string"}),
}
DESCRIPTIONS = {
    "observe": "Measure noisy states at the chosen times. Costs one simulator call.",
    "asf_test": "Measure original and transformed experiments. Angle in radians specifies rotation or reflection axis. Costs two calls.",
    "submit": "Record your current hypothesis and advance the round. Include your explanation in the final round.",
}


def tools_for(setup, initial=False):
    names = ["submit"] if initial else ["observe", "submit"]
    if not initial and setup == "falsify_tool":
        names.insert(1, "asf_test")
    return [dict(type="function", function=dict(name=n, parameters=SCHEMAS[n],
                                                description=DESCRIPTIONS[n])) for n in names]


def prompt(setup):
    return SETUPS[setup] + """
Unit mass particles move independently around a fixed source at the origin in dimensionless units.
Start at radius 0.5 to 2 and speed at most 1.2. Request strictly increasing times in [0,10].
Observations are [x,y,vx,vy] with independent Gaussian noise of standard deviation 0.01.
Missing observations are null. The detector radius is 3. You have 16 simulator calls across eight
experimental rounds. Submit a prior before any observations, then submit after each round.
Choose how to allocate calls. Use submit alone to finish the round. Use tool calls for all actions.
Give the signed radial force magnitude in r and any additional Cartesian components in x,y.
Use numerical constants, arithmetic, **, and exp, log, sqrt, sin, cos, tan, or abs.
For python_force supply a Python tuple expression (Fx,Fy) for the full force using x,y,r
and the same mathematical functions. reflection_x means reverse x, reflection_y means reverse y.
List every symmetry and conserved quantity you believe holds. explanation can be empty until
the final round, when you must explain the governing law and the experimental evidence for it."""


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow}
FUNCS = {name: getattr(sp, name) for name in ("sin", "cos", "exp", "log", "tan", "sqrt")}
FUNCS["abs"] = sp.Abs


def expression(node, variables):
    """Construct a symbolic expression from a restricted arithmetic syntax tree."""
    if isinstance(node, ast.Name) and node.id in variables:
        return sp.Symbol(node.id, real=True)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float) and math.isfinite(node.value):
        return sp.Float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = expression(node.operand, variables)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = expression(node.left, variables), expression(node.right, variables)
        return OPS[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS
            and len(node.args) == 1 and not node.keywords):
        return FUNCS[node.func.id](expression(node.args[0], variables))
    raise ValueError("Expected a mathematical expression in " + ", ".join(variables))


def parse(source, variables, pair=False):
    node = ast.parse(source.strip(), mode="eval").body
    if pair:
        if not isinstance(node, ast.Tuple) or len(node.elts) != 2:
            raise ValueError("python_force must be a pair of Cartesian expressions")
        return tuple(expression(item, variables) for item in node.elts)
    return expression(node, variables)


def validate_submission(args, final):
    jsonschema.validate(args, SCHEMAS["submit"])
    h = args["hypothesis"]
    parse(h["radial_force"], ("r",))
    if h["extra_force"]:
        for component in h["extra_force"].values():
            parse(component, ("x", "y"))
    parse(h["python_force"], ("x", "y", "r"), pair=True)
    if final and not args["explanation"].strip():
        raise ValueError("Final explanation required")
