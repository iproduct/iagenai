# Citation validation: `Blocked: unsupported citations`

The LangGraph demo only permits citations for paper IDs retrieved by the current worker run. The catalog can contain additional IDs that were *not* passed to the LLM as evidence. In the previous version, the planner did not select the `context` topic, but the model sometimes cited `[context-2026]`.

This revision includes `context` in the fixed worker plan. It also checks the draft before human review and allows **one** model-based repair attempt with the exact allowed IDs and evidence. If the repair still produces unsupported references, the final validation blocks saving (by design).

Run in PowerShell:

```powershell
python -m pip install -e '.[langgraph]'
python -m unittest discover -s tests -v
python examples/langgraph_research.py --offline --auto-approve
python examples/langgraph_research.py --auto-approve
```

Do not fix citation failures by accepting arbitrary IDs merely because they occur somewhere in the full catalog. A source must have been retrieved as evidence for that execution.
