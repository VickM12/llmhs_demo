import pathlib, json
import time, pathlib, json, numpy as np
from types import SimpleNamespace
from llmhs import (
    OpenAIEmbedder,
    HandshakeSession, SyntheticModelA, SyntheticModelB,
    evaluate, translate_A_to_B,
    pca_top_d, orthogonal_procrustes,
)
CACHE_DIR = pathlib.Path("out/anchor_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAPFILE = pathlib.Path("out/ab_map_v1.npz")

def make_corpus():
    return [
        "neural networks and backpropagation",
        "sacramental theology and the eucharist",
        "transformers: attention is all you need",
        "whiskey tasting notes: single malt vs bourbon",
        "satellite telemetry with rtl-sdr",
        "orthogonal procrustes and svd alignment",
        "ignatian spirituality and the examen",
        "assembly x64 windows sockets with schannel",
        "azure container apps and devops pipelines",
        "hobbits, dwarves, and the mines of moria",
        "gregorian chant and organum",
        "python numpy linear algebra",
        "c# dotnet vectorization and spans",
        "clipchamp workflow for podcast editing",
        "langgraph multi-agent orchestration",
    ]

def _cache_key(model_name: str, n_texts: int) -> pathlib.Path:
    safe = model_name.replace(":", "_").replace("/", "_")
    return CACHE_DIR / f"{safe}_{n_texts}.npy"

def embed_cached(embedder, texts, model_name: str):
    path = _cache_key(model_name, len(texts))
    if path.exists():
        return np.load(path)
    vecs = embedder.embed(texts)
    np.save(path, vecs)
    return vecs

def save_map(path: pathlib.Path, art):
    np.savez(path, P_A=art.P_A, P_B=art.P_B, R=art.R, mu_A=art.mu_A, mu_B=art.mu_B)

def load_map(path: pathlib.Path):
    d = np.load(path)
    return SimpleNamespace(
        P_A=d["P_A"], P_B=d["P_B"], R=d["R"],
        mu_A=d["mu_A"], mu_B=d["mu_B"],
        nonce_A="loaded", nonce_B="loaded",
        anchor_policy="loaded"
    )

# def main():
#     out_dir=pathlib.Path("out"); out_dir.mkdir(exist_ok=True)
#     #modelA,modelB=SyntheticModelA(96),SyntheticModelB(64)
#     modelA = OpenAIEmbedder(model="text-embedding-3-large")   # A-space
#     modelB = OpenAIEmbedder(model="text-embedding-3-small") 
#     session=HandshakeSession(b"demo-key")
#     anchors=[f"concept::{i}" for i in range(3000)]
#     print(f"[Anchors] Preparing {len(anchors)} anchors…")
#     art=session.negotiate(modelA,modelB,anchors,d=64)
#     print("[Anchors] Handshake negotiation finished")
#     print("[Eval] Running evaluation on test queries…")
#     metrics=evaluate(modelA,modelB,art,[f"query::{i}" for i in range(100)])
#     print("[Eval]",metrics)
#     xA=modelA.embed(["a test query"])[0]
#     xB_hat=translate_A_to_B(xA,art)
#     print("[Translate] A->B vector shape",xB_hat.shape)

#     from llmhs import build_B_index, query_from_A

#     docs = make_corpus()
#     print("[Retrieval] Building B index…")
#     index = build_B_index(modelB, docs, art)
#     print("[Retrieval] Index built with", len(docs), "docs")

#     queries = [
#         "attention heads and residual streams",
#         "x64 windows tls client in assembly",
#         "ignatian examen nightly reflection",
#         "single malt tasting wheel",
#         "rtl-sdr telemetry capture",
#     ]

#     for q in queries:
#         print(f"[Retrieval] Running query: {q}")
#         res = query_from_A(modelA, q, art, index, topk=5)
#         print(f"\n[Retrieval] Query: {q}")
#         print("  Top-5 AFTER alignment:")
#         for t, s in res["top_after"]:
#             print(f"    {s: .3f}  {t}")
#         print("  Top-5 BEFORE alignment:")
#         for t, s in res["top_before"]:
#             print(f"    {s: .3f}  {t}")

#         (out_dir/"session_summary.json").write_text(json.dumps(metrics,indent=2))

def main():
    out_dir = pathlib.Path("out"); out_dir.mkdir(exist_ok=True)

    # Real embedders
    modelA = OpenAIEmbedder(model="text-embedding-3-large")
    modelB = OpenAIEmbedder(model="text-embedding-3-small")

    # ----- Map: load if available, otherwise build once -----
    d = 96  # try 64/96/128; keep the plateau
    anchors = [f"anchor phrase {i}" for i in range(6000)]  # TODO: swap with real phrases

    if MAPFILE.exists():
        print(f"[Map] Loading existing map: {MAPFILE}")
        art = load_map(MAPFILE)
    else:
        print(f"[Anchors] Preparing {len(anchors)} anchors…")
        t0 = time.time()
        # cache anchor embeddings per model to avoid re-spend
        XA = embed_cached(modelA, anchors, getattr(modelA, "model", "A"))
        XB = embed_cached(modelB, anchors, getattr(modelB, "model", "B"))

        # reconcile dims via PCA, then learn Procrustes map
        Z_A, P_A, mu_A = pca_top_d(XA, d)
        Z_B, P_B, mu_B = pca_top_d(XB, d)
        R = orthogonal_procrustes(Z_A, Z_B)

        art = SimpleNamespace(P_A=P_A, P_B=P_B, R=R, mu_A=mu_A, mu_B=mu_B,
                              nonce_A="cached", nonce_B="cached",
                              anchor_policy="real-phrases:v1")
        print(f"[Anchors] Map learned in {time.time()-t0:.2f}s; saving to {MAPFILE}")
        save_map(MAPFILE, art)

    # ----- Eval -----
    print("[Eval] Running evaluation on test queries…")
    metrics = evaluate(modelA, modelB, art, [f"query::{i}" for i in range(100)])
    print("[Eval]", metrics)

    # ----- Translate one vector -----
    xA = modelA.embed(["a test query"])[0]
    xB_hat = translate_A_to_B(xA, art)
    print("[Translate] A->B vector shape", xB_hat.shape)

    # ----- Retrieval demo -----
    from llmhs import build_B_index, query_from_A
    docs = make_corpus()
    print("[Retrieval] Building B index…")
    index = build_B_index(modelB, docs, art)
    print("[Retrieval] Index built with", len(docs), "docs")

    queries = [
        "attention heads and residual streams",
        "x64 windows tls client in assembly",
        "ignatian examen nightly reflection",
        "single malt tasting wheel",
        "rtl-sdr telemetry capture",
    ]
    for q in queries:
        print(f"[Retrieval] Running query: {q}")
        res = query_from_A(modelA, q, art, index, topk=5)
        print(f"\n[Retrieval] Query: {q}")
        print("  Top-5 AFTER alignment:")
        for t, s in res["top_after"]:
            print(f"    {s: .3f}  {t}")
        print("  Top-5 BEFORE alignment:")
        for t, s in res["top_before"]:
            print(f"    {s: .3f}  {t}")

    # save metrics
    (out_dir / "session_summary.json").write_text(json.dumps(metrics, indent=2))


if __name__=="__main__": main()
