# Beam search explainer

`index.html` is a snapshot of the explainer page (a claude.ai artifact). It embeds
its data. To regenerate the beam-search trace data:

    python explainer/export_worlds.py   # grid/robot drawings + first trace -> explainer/data.json
    python explainer/export_trace.py    # round-by-round traces -> explainer/data2.json

`trace.py` re-implements `RankedSearch._run` with per-round logging; `export_trace.py`
asserts that the traced run makes the same choices as the untraced search.
