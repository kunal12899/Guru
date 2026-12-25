"""Project-manager layer: KPI definitions, a scorecard per run, and a PM agent
that reads the scorecard history and proposes next objectives.

  kpis.py       load + validate configs/kpis.toml, compute a KPI from observations
  observe.py    turn one run's outputs into a flat dict of observations
  scorecard.py  record snapshots, judge each KPI against target and history
  agent.py      the PM agent: rule-based analysis, optional LLM narrative, proposals

The agent proposes. It never edits configs/kpis.toml: targets change only when
Kunal edits that file.
"""
