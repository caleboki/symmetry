"""The registered pilot grid and proposed calibration settings."""
from .agent.protocol import SETUPS
from .worlds import World

DECODING = {"temperature": 1.0, "max_tokens": 4096}
SESSION_TOKENS = 32768
WORLDS = [
    (World("inverse_square"), 0.), (World("fractional", .00124), .05),
    (World("inverse_square", .0185), .5), (World("fractional"), 0.),
    (World("inverse_square", .00185), .05), (World("fractional", .0124), .5),
]


def grid(seeds):
    """Cycle the setups so even a five session calibration exercises all four."""
    setups = list(SETUPS)
    for seed in seeds:
        for offset in range(len(setups)):
            for i, (world, strength) in enumerate(WORLDS):
                yield world, strength, setups[(i + offset) % len(setups)], seed
