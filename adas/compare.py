"""Rule-based driver vs trained driver on the fixed scenarios.

    python -m adas.compare [runs/ppo.pt]
"""
import sys

from .controllers import policy as rules
from .evaluate import evaluate
from .scenarios import SCENARIOS
from .train import load_policy


def table(results):
    lines = ["| scenario | rules | rules max decel | learned | learned max decel |",
             "|---|---|---|---|---|"]
    a, b = results
    for name in SCENARIOS:
        cells = []
        for r in (a[name], b[name]):
            cells += ["pass" if r["pass"] else "fail", f"{r['max_decel']:.1f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    learned = load_policy(*sys.argv[1:2])
    print(table([evaluate(rules), evaluate(learned)]))
