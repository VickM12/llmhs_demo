import argparse
import json
import time
import pathlib
import hashlib
import secrets
import numpy as np
from types import SimpleNamespace
from llmhs import (
    OpenAIEmbedder,
    HandshakeSession,
    SyntheticModelA,
    SyntheticModelB,
    evaluate,
    translate_A_to_B,
    pca_top_d,
    orthogonal_procrustes,
    negotiate_anchors_synthetic, anchors_hash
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

def map_path_for(modelA_name: str, modelB_name: str, d: int, anchor_count: int, policy: str) -> pathlib.Path:
    safeA = modelA_name.replace("/", "_").replace(":", "_")
    safeB = modelB_name.replace("/", "_").replace(":", "_")
    name = f"map_{safeA}__{safeB}__d{d}__m{anchor_count}__{policy}.npz"
    return pathlib.Path("out") / name

def learn_map_from_cached(XA, XB, d: int):
    # Uses your existing pca_top_d & orthogonal_procrustes
    Z_A, P_A, mu_A = pca_top_d(XA, d)
    Z_B, P_B, mu_B = pca_top_d(XB, d)
    R = orthogonal_procrustes(Z_A, Z_B)
    from types import SimpleNamespace
    return SimpleNamespace(P_A=P_A, P_B=P_B, R=R, mu_A=mu_A, mu_B=mu_B)

def anchors_hash(texts):
        h = hashlib.sha256()
        for t in texts:
            h.update((t+"\n").encode("utf-8"))
        return h.hexdigest()[:16]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true",
                   help="force map rebuild/sweep even if a cached map exists")
    p.add_argument("--dims", type=str, default="32,48,64,96,128,192",
                   help="comma-separated reconciled dims to sweep when rebuilding")
    p.add_argument("--anchors", type=int, default=6000,
                   help="number of anchors to use if rebuilding")
    p.add_argument("--anchors-file", type=str, default="",
                   help="path to a txt/csv; one phrase per line (or CSV 'text' column)")
    return p.parse_args()

    
def load_anchors(path, limit):
    import csv, os
    if not path or not os.path.exists(path):
        return [f"anchor phrase {i}" for i in range(limit)]
    if path.lower().endswith(".csv"):
        rows=[]; 
        with open(path, newline="", encoding="utf-8") as f:
            r=csv.DictReader(f)
            for row in r:
                t=(row.get("text") or row.get("title") or "").strip()
                if t: rows.append(t)
                if len(rows)>=limit: break
        return rows
    # plain txt: one per line
    out=[]
    with open(path, encoding="utf-8") as f:
        for line in f:
            s=line.strip()
            if s: out.append(s)
            if len(out)>=limit: break
    return out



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
    args = parse_args()

    out_dir = pathlib.Path("out")
    out_dir.mkdir(exist_ok=True)

    # Real embedders
    modelA = OpenAIEmbedder(model="text-embedding-3-large")
    modelB = OpenAIEmbedder(model="text-embedding-3-small")

    # # ----- Anchors / config -----ORIGINAL
    # anchors = load_anchors(args.anchors_file, args.anchors)  # TODO: replace with real phrases
    # policy_id = "real-phrases:v1"
    # A_name = getattr(modelA, "model", "A")
    # B_name = getattr(modelB, "model", "B")

    # ----- Anchors / config (NEGOTIATED) -----
    policy_id = "synthetic-seed:v1"  # negotiation mode
    anchor_count = args.anchors or 3000  # choose your default count

    # Commit–reveal style negotiation (single-process demo)
    nonceA = secrets.token_hex(16)
    nonceB = secrets.token_hex(16)
    nego = negotiate_anchors_synthetic(n=anchor_count, nonceA=nonceA, nonceB=nonceB, mac_key=b"demo-key")

    anchors = nego.anchors  # deterministic, same for both sides
    A_name = getattr(modelA, "model", "A")
    B_name = getattr(modelB, "model", "B")


    # Discover an existing map for this config unless --rebuild
    pattern = (
        f"map_{A_name.replace('/','_').replace(':','_')}__"
        f"{B_name.replace('/','_').replace(':','_')}__d*__m{len(anchors)}__{policy_id}.npz"
    )
    existing = list(pathlib.Path("out").glob(pattern))

    if existing and not args.rebuild:
        mapfile = max(existing, key=lambda p: p.stat().st_mtime)  # newest
        print(f"[Map] Loading existing map: {mapfile.name}")
        art = load_map(mapfile)
        try:
            with np.load(mapfile, allow_pickle=False) as z:
                if "meta" in z.files:
                    meta = json.loads(str(z["meta"]))
                    print(f"[Map] Meta: policy={meta['policy']}, d={meta['d']}, "
                        f"anchors={meta['anchors']}, A={meta['modelA']}, B={meta['modelB']}")
                    expected = {
                        "policy": policy_id,             # NEW
                        "anchors": len(anchors),
                        "modelA": A_name,
                        "modelB": B_name,
}
                    if any(meta[k] != v for k, v in expected.items()):
                        raise RuntimeError(f"Map/config mismatch: {meta} vs {expected}")
        except Exception as e:
            print(f"[Map] (no meta) {e}")
    else:
        # ----- Embed anchors (cached) -----
        print(f"[Anchors] Preparing {len(anchors)} anchors…")
        XA = embed_cached(modelA, anchors, A_name)
        XB = embed_cached(modelB, anchors, B_name)

        # ----- Sweep reconciled dims -----
        Ds = [int(x) for x in args.dims.split(",")]
        print("[Sweep] Evaluating d across", Ds)

        results = []
        for d in Ds:
            t0 = time.time()
            art_try = learn_map_from_cached(XA, XB, d)
            metrics_try = evaluate(modelA, modelB, art_try, [f"query::{i}" for i in range(200)])
            elapsed = time.time() - t0
            results.append((d, metrics_try["cos_after"], metrics_try["cos_before"], elapsed))
            print(f"[Sweep] d={d:<3} AFTER={metrics_try['cos_after']:.4f} "
                  f"(BEFORE={metrics_try['cos_before']:.4f})  {elapsed:.2f}s")

        # Pick best by AFTER and save versioned map
        results.sort(key=lambda x: x[1], reverse=True)
        d_best, after_best, before_best, _ = results[0]
        print(f"[Sweep] BEST d={d_best} with AFTER={after_best:.4f} (BEFORE={before_best:.4f})")

        art = learn_map_from_cached(XA, XB, d_best)
        MAPFILE = map_path_for(A_name, B_name, d_best, len(anchors), policy_id)
        np.savez(
            MAPFILE,
            P_A=art.P_A, P_B=art.P_B, R=art.R, mu_A=art.mu_A, mu_B=art.mu_B,
            meta=json.dumps({
                "policy": policy_id,
                "d": d_best,
                "anchors": len(anchors),
                "anchor_hash": anchors_hash(anchors),
                "modelA": A_name,
                "modelB": B_name,
                "seed_A_b64": getattr(nego, "seed_A_b64", None),
                "seed_B_b64": getattr(nego, "seed_B_b64", None),
                "nonceA": nonceA,
                "nonceB": nonceB,
            })
        )
        print(f"[Map] Saved {MAPFILE.name}")

        print("[Map] Meta:",
            json.dumps({
                "policy": policy_id,
                "d": d_best,
                "anchors": len(anchors),
                "anchor_hash": anchors_hash(anchors),
                "modelA": A_name,
                "modelB": B_name,
            }, indent=2))

        sweep_report = {
            "models": {"A": A_name, "B": B_name},
            "policy": policy_id,
            "anchor_count": len(anchors),
            "anchor_hash": anchors_hash(anchors),
            "results": [{"d": d, "after": float(a), "before": float(b), "secs": float(s)}
                        for (d, a, b, s) in results]
        }
        pathlib.Path("out/sweep_results.json").write_text(json.dumps(sweep_report, indent=2))
        print("[Sweep] Wrote out/sweep_results.json")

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

    # Save metrics
    (out_dir / "session_summary.json").write_text(json.dumps(metrics, indent=2))

if __name__=="__main__": main()
