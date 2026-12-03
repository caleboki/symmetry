"""The registered pilot grid and proposed calibration settings."""
from .agent.protocol import SETUPS
from .worlds import World

DECODING = {"temperature": 1.0, "max_tokens": 4096}
DECODING_OVERRIDES = {"gemma-4-26b-a4b-it": {"reasoning_effort": "minimal"}}
APPROVED_PILOT_TOKENS = {"gemini-3.5-flash-lite": 2250, "gemma-4-26b-a4b-it": 15300}
SEEDS = {"calibration": (101,), "pilot": (1, 2, 3)}
WORLDS = [
    (World("inverse_square"), 0.), (World("fractional", .00124), .05),
    (World("inverse_square", .0185), .5), (World("fractional"), 0.),
    (World("inverse_square", .00185), .05), (World("fractional", .0124), .5),
]


def session_decoding(model):
    return DECODING | DECODING_OVERRIDES.get(model, {})


def session_token_budget(model, tag):
    if tag == "calibration":
        return 131072
    if model.startswith("scripted_"):
        return 2250
    if model not in APPROVED_PILOT_TOKENS:
        raise ValueError(f"No approved pilot budget for {model}. Run calibration and obtain approval first.")
    return APPROVED_PILOT_TOKENS[model]


def grid(seeds):
    """Complete all 24 combinations per seed in ascending seed order."""
    setups = list(SETUPS)
    for seed in sorted(seeds):
        for offset in range(len(setups)):
            for i, (world, strength) in enumerate(WORLDS):
                yield world, strength, setups[(i + offset) % len(setups)], seed
