# LLM Handshake Protocol — Demo (LLMHS) Patent Pending

A small, working demonstration of cross-model embedding interoperability:
Client/Server hellos, nonce attestation, anchor negotiation, PCA reconciliation,
and an orthogonal Procrustes map—then a quick eval, a single A→B translation,
and BEFORE/AFTER retrieval on a tiny corpus.

## What this demo proves
- **Handshake:** ClientHello/ServerHello, nonces, shared HMAC.
- **Alignment:** Anchor embeddings → PCA(d) → orthogonal R.
- **Attestation:** Same HMAC on both sides for the learned map.
- **Effect:** Mean cosine **AFTER** ≫ **BEFORE** on held-out queries.
- **Utility:** Translate A→B vector; retrieval quality improves **AFTER**.

## Prereqs
- Python 3.10+
- (Optional) OpenAI API key for real embeddings  
  On Windows PowerShell:
  ```powershell
  $env:OPENAI_API_KEY="YOUR_KEY"
  ```
- On macOS/Linux:

  export OPENAI_API_KEY="YOUR_KEY"

## Install
python -m venv .venv

 Windows
- .venv\Scripts\Activate.ps1
  
 macOS/Linux
 - source .venv/bin/activate
  
pip install -r requirements.txt

## Run

Fast path (loads newest compatible map if present):

python demo.py

Force rebuild (re-embed anchors and sweep dimensions):

python demo.py --rebuild
python demo.py --rebuild --dims 24,32,40 --anchors 8000


Use your own anchors and retrieval corpus:

anchors.txt: one phrase per line (or CSV with a 'text' column)
corpus.txt: one doc/snippet per line
python demo.py --rebuild --anchors-file anchors.txt --index-file corpus.txt --topk 8

## Common flags

--rebuild — ignore cached maps; recompute from anchors.

--dims "32,48,64" — candidate PCA dimensions to sweep.

--anchors 6000 — number of anchor phrases to embed.

--anchors-file path — load real anchors from file (txt/csv).

--index-file path — load retrieval docs from file (txt).

--topk 5 — retrieval list size.

--openai - use OpenAI's embedding models

## What you’ll see

Meta on save/load: policy, d, anchor count, model names.

Eval: mean cosine BEFORE vs AFTER on held-out queries.

Translate: prints A→B vector shape.

Retrieval: top-K BEFORE vs AFTER rankings.

Example (abbrev):

[Anchors] Preparing 8000 anchors…
[Sweep] d=32 AFTER=0.6597 (BEFORE=-0.0085)
[Map] Saved map_text-embedding-3-large__text-embedding-3-small__d32__m8000__real-phrases:v1.npz
[Map] Meta: { "policy": "real-phrases:v1", "d": 32, "anchors": 8000, ... }
[Eval] {'cos_before': -0.0595, 'cos_after': 0.6696}
[Translate] A->B vector shape (1536,)
[Retrieval] Query: attention heads and residual streams
  Top-5 AFTER alignment: ...
  Top-5 BEFORE alignment: ...

Outputs

Everything lands in out/:

map_*.npz — learned map (P_A, P_B, R, means, meta).

sweep_results.json — d-sweep metrics.

session_summary.json — final eval metrics.

Repo layout
llmhs_demo/
├─ llmhs.py          # protocol + math + embed wrappers
├─ demo.py           # the demo (this is the only entry point)
├─ out/              # artifacts (gitignored)
└─ .gitignore

Notes & guardrails

Anchor quality > quantity. Real, diverse anchors beat synthetic strings.

Keep d small (≈32) unless a larger held-out eval says otherwise.

Cost discipline: anchors and evals are cached; rebuild only when needed.

Integrity: the map’s HMAC must match on both sides—else reject it.

This is a demo, not a product. It shows the handshake, the alignment, and its
effect—nothing more, nothing less.
