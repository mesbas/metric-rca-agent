# Metric Root-Cause Agent

**"Revenue is down 4%. Why?"** This agent answers that question the way a good analyst would. It drills into the data one dimension at a time, splits the change into volume and price effects, finds when it started, and then checks its own answer before reporting.

Part of an applied line of work that builds on [Governed Decision-Intelligence (2023)](https://github.com/mesbas/governed-decision-intelligence): before a decision can be governed, someone has to explain what is actually happening in the numbers.

## How the agent works

```mermaid
flowchart TD
    Q[Metric moved?] -->|within noise band| N[Report: no significant change]
    Q --> L[Break the current scope down by every remaining dimension]
    L --> P{Does one segment own far more<br/>of the change than its size?}
    P -->|yes| F[Drill into it, record the finding] --> L
    P -->|no| V[Volume vs. price decomposition]
    V --> O[Change-point: when did it start?]
    O --> S[Self-check: share explained,<br/>is the rest of the business flat?]
    S --> R[Report + full tool trace]
```

The key idea is **surprise**: a segment's share of the change minus its share of the baseline. A region that's half the business and makes up half of a drop isn't the cause. A region that's 22% of the business and makes up 109% of the drop is. Ranking by surprise keeps the agent from blaming big segments just because they're big, and lets it say "this is broad-based" when nothing stands out.

All arithmetic runs in deterministic tools (`rca/tools.py`). An LLM is optional and only rewrites the finished report for an executive reader (`rca/llm.py`), with instructions not to add numbers of its own.

## Quick start

```bash
pip install -e ".[dev]"
python -m rca.demo
pytest

# optional LLM executive summary
pip install -e ".[llm]" && export ANTHROPIC_API_KEY=...
python -m rca.demo --narrate
```

In the demo, APAC app orders are cut about 60% from Oct 18. Total revenue moves only −4.2%, so it's easy to miss on a dashboard.

```
Conclusion: region=APAC / channel=app accounts for 103% of the 4.2% drop
(the rest of the business moved +0.1%), driven by order volume (-47.9%),
starting around 2026-10-18.

| Step | Dimension | Segment | Segment change | Share of total change |
| 1    | region    | APAC    | -20.7%         | 109%                  |
| 2    | channel   | app     | -49.1%         | 103%                  |
```

The report ends with the full agent trace: every breakdown it ran, why it drilled where it did, and why it stopped.

## Tested scenarios

| Scenario | Expected behavior |
|---|---|
| No incident | "No significant change" |
| Localized volume drop | Isolates region + channel, volume effect dominates, onset within a day |
| Price cut on one product | Isolates the product, price effect dominates |
| Uniform 15% drop everywhere | Refuses to blame any one segment, reports a broad-based drop |
| Localized spike | Handles increases as well as drops |

## Using your own data

Any fact table with a date column, categorical dimensions and additive metrics works:

```python
from rca import MetricStore, RCAAgent
agent = RCAAgent(MetricStore(df), dimensions=["region", "channel", "product"])
print(agent.run("revenue", ("2026-10-01", "2026-10-14"), ("2026-10-15", "2026-10-28")).to_markdown())
```

To run on a warehouse, swap `MetricStore` for an implementation that issues SQL. The agent only depends on `total`, `breakdown`, `volume_price`, `daily` and `change_point`.

## License

MIT
