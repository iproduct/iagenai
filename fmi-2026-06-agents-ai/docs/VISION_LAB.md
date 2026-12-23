# Demo E — Image intake pipeline (local Ollama vision)

**Goal:** Validate, normalize and analyze a photograph of an IT asset label, then
produce a structured record and save both the processed image and JSON report.
This is a full local lab, not a cloud API integration.

## Model selection for GTX 1080 8 GB

Recommended: **`qwen2.5vl:3b`** (Ollama model download ~3.2 GB). It is
vision-enabled and relatively small, with strong document/text-image use cases.
Alternative: **`gemma3:4b`** (~3.4 GB model download), also accepts images.
Neither model size equals total VRAM use; context cache, image embeddings,
allocation overhead and operating system reduce headroom. Expect slow decoding
on older hardware; run only one model request at a time.

Avoid `llama3.2-vision:11b`, 12B+ VLMs and very large images for this workstation.

References:
- https://ollama.com/library/qwen2.5vl
- https://ollama.com/library/gemma3
- https://docs.ollama.com/api/chat
- https://docs.ollama.com/gpu

## Install and run

From `agentic_local_lab/` after installing the base package:

```bash
# Local inference server, already described in main README:
ollama pull qwen2.5vl:3b
ollama list

# Python 3.11+ and Pillow; Ollama is installed separately:
python -m pip install -e '.[vision]'
cp .env.example .env    # skip if you already have an .env

# Default bundled synthetic image; actual model inference:
python examples/vision_asset_intake.py \
  --image data/vision/asset_label.png \
  --model qwen2.5vl:3b --namespace student1

# Use your own image, including a photo of a generic device label:
python examples/vision_asset_intake.py --image /path/to/label.jpg

# Reproducible fixture run — does NOT call Ollama or assess model accuracy:
python examples/vision_asset_intake.py --offline

# All unit tests, including non-GPU vision tests:
python -m unittest discover -s tests -v
```

Windows PowerShell: use `py -3.11 -m venv .venv`, activate the environment,
`python -m pip install -e ".[vision]"` and the same Python commands. Be sure
Ollama is running and accessible at `http://127.0.0.1:11434`.

If Ollama runs out of GPU memory, stop other model workloads with `ollama stop MODEL`,
check `ollama ps` and `nvidia-smi`, then reduce `--longest-edge 768` and
`--num-ctx 1536` (or 1024 if needed). The script's default context is 2048.

## Pipeline stages

1. **Validate** image file, type (PNG/JPEG/WebP), maximum bytes (12 MiB) and
   pixel count (20 megapixels).
2. **Normalize** EXIF orientation, convert RGBA to RGB, resize to a 1024-pixel
   longest edge and encode as clean JPEG (metadata is not copied).
3. **Analyze** through Ollama native `/api/chat` using an image message (base64)
   and the local VLM. This example uses `format: "json"`.
4. **Validate output** with required fields, types and bounds; reject malformed
   output. Missing serials or uncertainty flags trigger human review.
5. **Persist** the processed image and JSON report in the existing SQLite-backed
   artifact store, with SHA-256 integrity checking and namespace scoping.
6. **Remember** the processing event as episodic memory, but do *not* promote
   unverified model-derived labels to authoritative semantic memory.

## What the result means

The generated record includes `asset_id`, `category`, `manufacturer`, `model`,
`serial_number`, `condition`, `visible_text`, `uncertainties`, and `needs_review`.
The VLM may misread text and return inaccurate values even with structured JSON.
**A valid schema is not proof of factual accuracy.** The visual example is synthetic.
The offline fixture is explicitly marked as fixture output.

## Lecturer exercise and evaluation

- Start with the generated asset label. Compare output to the visible text.
- Rotate the image and confirm EXIF/normalization handling.
- Re-run at 768 and 1024 longest-edge settings; compare text accuracy and speed.
- Blank or obscure the serial number; verify missing data is not invented.
- Use `--namespace other-class` and explain why per-user namespaces are *not*
  enterprise authorization by themselves.
- Review `needs_review` and discuss human verification before updating CMDB.
- Ask students to extend the demo with a separate safe OCR engine, then compare
  model extraction with OCR on a held-out test set (not implemented here).

## Security limitations

Do not submit private photographs or identity documents without a consent and
retention process. Image text is an **untrusted input** and may contain prompt
injection. This educational demo has no login/authentication, redaction service,
malware scanning or production-grade tenant isolation. Production integration
requires authenticated namespaces, retention controls, scoped object storage
access, logging, approval and an independent truth-checking step.
