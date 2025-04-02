"""Demo: APAC app orders fall ~60% from Oct 18. Can the agent find it?

Run with:  python -m rca.demo            (deterministic report)
           python -m rca.demo --narrate  (plus an LLM executive summary)
"""

from __future__ import annotations

import sys

from .agent import RCAAgent
from .data import DIMENSIONS, Incident, generate_sales
from .tools import MetricStore


def main() -> None:
    df = generate_sales(incident=Incident(start="2026-10-18", filters={"region": "APAC", "channel": "app"}, volume_mult=0.4))
    agent = RCAAgent(MetricStore(df), DIMENSIONS)
    report = agent.run("revenue", baseline=("2026-10-01", "2026-10-14"), current=("2026-10-15", "2026-10-28"))
    print(report.to_markdown())
    if "--narrate" in sys.argv:
        from .llm import narrate

        print("## Executive summary (LLM)\n")
        print(narrate(report))


if __name__ == "__main__":
    main()
