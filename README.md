# LLM Handshake Demo (LLMHS)
This demo shows a local simulation of the **LLM Handshake Protocol** for cross-model embedding interoperability.

## Features
- ClientHello/ServerHello with nonces and integrity HMACs
- Anchor-policy negotiation with synthetic anchors
- PCA dimensional reconciliation
- Orthogonal Procrustes alignment (rotation matrix R)
- Cosine similarity evaluation BEFORE vs AFTER alignment
- JSON session summary written to `out/`

## New: live retrieval & translation
Running `python demo.py` now also:
- Builds a small B-space document index
- Issues A-space queries and shows Top-5 BEFORE vs AFTER alignment
- Demonstrates full-vector translation A→B for a single query

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python demo.py
```
