**Windows classroom setup:** see [WINDOWS_SETUP.md](WINDOWS_SETUP.md). Check `python scripts/check_langgraph_sqlite.py` before class; RustFS Launcher is simpler than a Linux shell service.

# Lecturer demonstration sequence (25–40 minutes)

## Before class

1. Install Ollama, download `qwen2.5:3b` on a reliable network.
2. Test `ollama ps` after a model call and avoid simultaneous model workloads.
3. Install packages in the appropriate virtual environment.
4. Check `python -m unittest discover -s tests -v`.
5. Run the core demo once using `--offline`, then with the model.
6. If doing the RustFS portion, install the native RustFS binary and generate matching local credentials; check ports 9000 and 9001.

## In-class sequence

- **5 minutes:** `health`, `research --offline` and citation-ID validator.
- **8 minutes:** Ollama-assisted brief, `remember`/`recall`, restart application to prove persistence.
- **8 minutes:** LangGraph supervisor/Send workers, interrupt, process restart, resume with thread ID.
- **8 minutes:** DSPy baseline vs BootstrapFewShot; precompute optimizer results if GTX 1080 is too slow.
- **6 minutes:** Native RustFS S3 artifact upload and SHA-256 verification (no Docker); point out that metadata is stored in SQLite.

## Exercise ideas

- Add a new paper to the JSON catalog and verify it becomes retrievable.
- Change the memory namespace; prove that another namespace cannot retrieve the item.
- Modify an artifact and observe the checksum exception.
- Change DSPy priority rubric and compare held-out accuracy.
- Add a tool-approval policy to LangGraph for a hypothetical external side effect.

## Caveats

- LLM quality depends on local model; not all claims are validated beyond citation ID membership.
- Do not interpret deterministic local paper workers as independent LLM reasoners; they intentionally model orchestration without GPU-overloading parallel model calls.
- GPU runtime and optional package compatibility were not verified in the creation container. Tests covered core offline modules only.
- Do not publicly expose Ollama or RustFS; the local RustFS lab binds to loopback and uses non-default credentials.

## Additional vision lab — 10–15 minutes

- Download vision model before the lecture (`ollama pull qwen2.5vl:3b`); keep
  text and vision demos sequential to avoid GTX 1080 memory contention.
- Show `data/vision/asset_label.png`, run `--offline` first and state explicitly
  that it is a deterministic fixture, not a model evaluation.
- Run a real `qwen2.5vl:3b` request, inspect `extraction` and the `needs_review`
  field, and locate the image/report artifact IDs in `.lab_state`.
- Re-run with a different namespace and discuss how a production CMDB integration
  must authenticate users and require human review.
- Use `docs/VISION_LAB.md` for further exercises and failure modes.
