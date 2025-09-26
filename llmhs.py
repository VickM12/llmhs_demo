from __future__ import annotations

import os, json, base64, hashlib, secrets, dataclasses, time, math
import hmac as pyhmac
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np

# Crypto primitives
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey
)
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey, X25519PublicKey
)
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes, hmac as chmac, serialization


# =============== Utilities ===============

def b64(x: bytes) -> str:
    return base64.b64encode(x).decode("ascii")

def u64(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))

def sha256(b: bytes) -> bytes:
    h = hashes.Hash(hashes.SHA256())
    h.update(b)
    return h.finalize()

def canonical_json_bytes(obj: Dict[str, Any]) -> bytes:
    """
    Deterministic JSON canonicalization (for transcript hash th0 and MAC payloads):
    - keys sorted
    - compact separators
    - UTF-8 bytes
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# =============== Keys & Session KDF ===============

def generate_identity_keypair() -> Tuple[Ed25519PrivateKey, bytes]:
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return priv, pub

def generate_ephemeral_keypair() -> Tuple[X25519PrivateKey, bytes]:
    priv = X25519PrivateKey.generate()
    pub = priv.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return priv, pub

def pubkey_fingerprint(pub_bytes: bytes) -> str:
    return sha256(pub_bytes).hex()

def derive_session_keys(
    ek_priv: X25519PrivateKey,
    ek_peer_pub_bytes: bytes,
    nonceA: bytes,
    nonceB: bytes,
    ikA_fpr: str,
    ikB_fpr: str,
    ver: str = "LLMHS-0.3",
) -> Tuple[bytes, bytes]:
    """
    Derive (sk_enc, sk_mac) using ECDH(X25519) + HKDF-SHA256 over a context that binds ver & nonces & identity fingerprints.
    """
    ek_peer_pub = X25519PublicKey.from_public_bytes(ek_peer_pub_bytes)
    ecdh = ek_priv.exchange(ek_peer_pub)  # 32 bytes

    ctx = (b"LLMHSP/KDF" + ver.encode("ascii") + nonceA + nonceB
           + ikA_fpr.encode("ascii") + ikB_fpr.encode("ascii"))
    salt = sha256(ctx)

    hkdf = HKDF(algorithm=hashes.SHA256(), length=64, salt=salt, info=b"LLMHSP/keys")
    okm = hkdf.derive(ecdh)
    sk_enc, sk_mac = okm[:32], okm[32:64]
    return sk_enc, sk_mac


# =============== Transcript Hash (th0) ===============

def compute_th0(context: Dict[str, Any]) -> bytes:
    """
    'context' must include (as strings):
      ver, nonceA, nonceB, ikA_fpr, ikB_fpr, ekA_pub, ekB_pub, model_meta_A, model_meta_B, policy
    Byte values are to be base64-encoded strings inside JSON.
    """
    return sha256(canonical_json_bytes(context))


# =============== Identity Proofs ===============

def sign_idproof(ik_priv: Ed25519PrivateKey, th0: bytes, role_tag: bytes) -> bytes:
    """
    role_tag must be b"LLMHSP/ID-A" or b"LLMHSP/ID-B".
    """
    return ik_priv.sign(role_tag + th0)

def verify_idproof(ik_pub_bytes: bytes, sig: bytes, th0: bytes, role_tag: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(ik_pub_bytes).verify(sig, role_tag + th0)
        return True
    except Exception:
        return False


# =============== Envelopes (sid/ctr/HMAC) ===============

def session_id_from_th0(th0: bytes) -> str:
    return sha256(b"LLMHSP/SID" + th0).hex()

def make_envelope(sid_hex: str, ctr: int, body: Dict[str, Any], sk_mac: bytes) -> Dict[str, Any]:
    """
    MAC over canonical bytes of {'hdr': {'sid': ..., 'ctr': ...}, 'body': {...}}.
    """
    hdr = {"sid": sid_hex, "ctr": ctr}
    payload = {"hdr": hdr, "body": body}
    payload_bytes = canonical_json_bytes(payload)
    h = chmac.HMAC(sk_mac, hashes.SHA256())
    h.update(payload_bytes)
    mac = h.finalize()
    return {"sid": sid_hex, "ctr": ctr, "body": body, "mac": b64(mac)}

def verify_envelope(envelope: Dict[str, Any], sk_mac: bytes) -> bool:
    expected = {"hdr": {"sid": envelope["sid"], "ctr": envelope["ctr"]}, "body": envelope["body"]}
    payload_bytes = canonical_json_bytes(expected)
    h = chmac.HMAC(sk_mac, hashes.SHA256())
    h.update(payload_bytes)
    try:
        h.verify(u64(envelope["mac"]))
        return True
    except Exception:
        return False


# =============== Demo HMAC (commit) helper ===============

def hmac_sha256_demo(key: bytes, *parts: bytes) -> str:
    """
    Demo-only HMAC helper using stdlib for simple commit strings.
    Prefer cryptography HMAC for protocol envelopes (used above).
    """
    m = pyhmac.new(key, digestmod=hashlib.sha256)
    for p in parts:
        m.update(p)
    return b64(m.digest())


# =============== Math: PCA / Procrustes / Cosine ===============

def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return np.sum(an * bn, axis=1)

def pca_top_d(X: np.ndarray, d: int):
    mu = X.mean(axis=0)
    Xc = X - mu
    U, S, VT = np.linalg.svd(Xc, full_matrices=False)
    V = VT.T[:, :d]
    Z = Xc @ V
    return Z, V, mu

def orthogonal_procrustes(Za: np.ndarray, Zb: np.ndarray) -> np.ndarray:
    M = Za.T @ Zb
    U, _, VT = np.linalg.svd(M, full_matrices=True)
    R = U @ VT
    # Handle improper rotation (reflection)
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ VT
    return R


# =============== Handshake metadata ===============

@dataclass
class ClientHello:
    protocol: str = "LLMHS-0.3"
    nonce: str = dataclasses.field(default_factory=lambda: secrets.token_hex(16))

@dataclass
class ServerHello:
    protocol: str = "LLMHS-0.3"
    nonce: str = dataclasses.field(default_factory=lambda: secrets.token_hex(16))
    anchor_policy: str = "synthetic-seed:v1"

@dataclass
class Peer:
    ik_priv: Ed25519PrivateKey
    ik_pub: bytes
    ek_priv: X25519PrivateKey
    ek_pub: bytes
    model_meta: Dict[str, Any]


# =============== Anchor Negotiation (two modes) ===============

@dataclass
class AnchorNegotiationResult:
    anchors: List[str]
    policy_id: str
    seed_A_b64: str | None = None
    seed_B_b64: str | None = None
    mode: str = "synthetic-seed:v1"

def _det_bytes(*parts: bytes) -> bytes:
    m = hashlib.sha256()
    for p in parts:
        m.update(p)
    return m.digest()

def _derive_joint_seed(seedA: bytes, seedB: bytes, nonceA: str, nonceB: str) -> bytes:
    # order-independent mix, bound to session nonces
    parts = sorted([seedA, seedB], key=lambda x: x)
    return _det_bytes(parts[0], parts[1], nonceA.encode(), nonceB.encode())

def _synthetic_vocab(n: int, joint_seed: bytes) -> List[str]:
    rng = np.random.default_rng(int.from_bytes(_det_bytes(b"vocab", joint_seed), "big") % (2**63))
    stems = ["anchor", "concept", "token", "vector", "phrase", "node", "seed", "glyph"]
    mods  = ["alpha","beta","gamma","delta","theta","lambda","omega","prime","core","edge","harmonic"]
    out = []
    for i in range(n):
        s = stems[rng.integers(0, len(stems))]
        m = mods[rng.integers(0, len(mods))]
        out.append(f"{s}:{m}:{i}")
    return out

def negotiate_anchors_synthetic(n: int, nonceA: str, nonceB: str, mac_key: bytes) -> AnchorNegotiationResult:
    # Commit–reveal over random seeds; DEMO prints secrets — do NOT log seeds in production.
    seedA = secrets.token_bytes(32)
    seedB = secrets.token_bytes(32)
    commitA = hmac_sha256_demo(mac_key, b"commitA", nonceA.encode(), nonceB.encode(), seedA)
    commitB = hmac_sha256_demo(mac_key, b"commitB", nonceA.encode(), nonceB.encode(), seedB)

    print("[Negotiation] Client A nonce:", nonceA)
    print("[Negotiation] Client B nonce:", nonceB)
    print("[Negotiation] Seed A (b64):", b64(seedA))
    print("[Negotiation] Seed B (b64):", b64(seedB))
    print("[Negotiation] Commit A (b64):", commitA[:32], "…")
    print("[Negotiation] Commit B (b64):", commitB[:32], "…")

    joint = _derive_joint_seed(seedA, seedB, nonceA, nonceB)
    print("[Negotiation] Joint seed (hex):", joint.hex()[:32], "…")

    anchors = _synthetic_vocab(n, joint)
    print(f"[Negotiation] Derived {len(anchors)} anchors, sample:", anchors[:5])

    return AnchorNegotiationResult(
        anchors=anchors,
        policy_id="synthetic-seed:v1",
        seed_A_b64=b64(seedA),
        seed_B_b64=b64(seedB),
        mode="synthetic-seed:v1",
    )

def negotiate_anchors_shared_ids(candidates_A: List[str], candidates_B: List[str], limit: int) -> AnchorNegotiationResult:
    setA, setB = set(candidates_A), set(candidates_B)
    inter = list(setA.intersection(setB))
    inter.sort(key=lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    anchors = inter[:limit]
    return AnchorNegotiationResult(anchors=anchors, policy_id="shared-ids:v1", mode="shared-ids:v1")

def anchors_hash(texts: List[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update((t + "\n").encode("utf-8"))
    return h.hexdigest()[:16]


# =============== Providers / Synthetic Models ===============

class OpenAIEmbedder:
    """
    Thin wrapper around OpenAI embeddings (requires OPENAI_API_KEY env).
    Not used in __main__ demo, but provided for real runs.
    """
    def __init__(self, model: str, batch_size: int = 128, max_retries: int = 5):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries

    def embed(self, texts: List[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            print(f"[Embed:{self.model}] Batch {i//self.batch_size+1}/{math.ceil(len(texts)/self.batch_size)} ({len(chunk)} texts)")
            for attempt in range(self.max_retries):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=chunk)
                    vecs.extend([d.embedding for d in resp.data])
                    break
                except Exception:
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt * 0.5)
        return np.array(vecs, dtype=float)

class SyntheticModelA:
    def __init__(self, dim: int): self.dim = dim
    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for i, t in enumerate(texts):
            s = int(hashlib.sha256(t.encode()).hexdigest()[:16], 16) % (2 ** 32)
            r = np.random.default_rng(s)
            out[i] = r.normal(0, 1, self.dim)
        return out

class SyntheticModelB:
    def __init__(self, dim: int):
        self.dim = dim
        rng = np.random.default_rng(37)
        Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        self.Q = Q
    def embed(self, texts: List[str]) -> np.ndarray:
        base = SyntheticModelA(self.dim).embed(texts)
        rng = np.random.default_rng(99)
        return base @ self.Q + 0.05 * rng.normal(size=base.shape)


# =============== Artifacts & Evaluation ===============

@dataclass
class SessionArtifacts:
    P_A: np.ndarray
    P_B: np.ndarray
    R: np.ndarray
    mu_A: np.ndarray
    mu_B: np.ndarray
    nonce_A: str
    nonce_B: str
    hmac_A: str
    hmac_B: str

def build_B_index(modelB, docs: List[str], art: SessionArtifacts) -> Dict[str, np.ndarray]:
    """
    Precompute reconciled-space vectors for B-side documents.
    Returns a dict with normalized Z_B vectors for fast cosine search.
    """
    XB = modelB.embed(docs)                                  # (N, d_modelB)
    ZB = (XB - art.mu_B) @ art.P_B                           # (N, d_reconciled)
    ZB = ZB / (np.linalg.norm(ZB, axis=1, keepdims=True) + 1e-12)
    return {"docs": np.array(docs, dtype=object), "ZB": ZB}

def query_from_A(modelA, query: str, art: SessionArtifacts, index: Dict[str, np.ndarray], topk: int = 5):
    """
    Compare BEFORE vs AFTER alignment rankings for a single A-side query.
    Returns top-5 lists for both states.
    """
    # Embed query in A, project to reconciled space
    xA  = modelA.embed([query])[0]                           # (d_modelA,)
    zA  = (xA - art.mu_A) @ art.P_A                          # (d_reconciled,)
    zA  = zA / (np.linalg.norm(zA) + 1e-12)

    # AFTER alignment: rotate into B reconciled space
    zAm = zA @ art.R
    zAm = zAm / (np.linalg.norm(zAm) + 1e-12)

    # Cosine scores BEFORE vs AFTER
    sims_before = index["ZB"] @ zA                           # (N,)
    sims_after  = index["ZB"] @ zAm                          # (N,)

    # Top-k
    order_after  = np.argsort(-sims_after)[:topk]
    order_before = np.argsort(-sims_before)[:topk]

    top_after  = [(str(index["docs"][i]), float(sims_after[i]))  for i in order_after]
    top_before = [(str(index["docs"][i]), float(sims_before[i])) for i in order_before]

    return {"query": query, "top_before": top_before, "top_after": top_after}

def evaluate(modelA, modelB, art: SessionArtifacts, texts: List[str]) -> Dict[str, float]:
    XA, XB = modelA.embed(texts), modelB.embed(texts)
    ZA = (XA - art.mu_A) @ art.P_A
    ZB = (XB - art.mu_B) @ art.P_B
    cos_before = cosine_sim(ZA, ZB).mean()
    cos_after  = cosine_sim(ZA @ art.R, ZB).mean()
    return {"cos_before": float(cos_before), "cos_after": float(cos_after)}

def translate_A_to_B(xA: np.ndarray, art: SessionArtifacts) -> np.ndarray:
    zA = (xA - art.mu_A) @ art.P_A
    zB = zA @ art.R
    return zB @ art.P_B.T + art.mu_B


# =============== Commit Helpers (bind to sid/th0) ===============

def anchors_commit(sk_mac: bytes, sid: str, th0: bytes, anchors: List[str], policy_id: str, ctr: int) -> Dict[str, Any]:
    body = {
        "type": "ANCHORS_COMMIT",
        "policy": policy_id,
        "anchors_hash": anchors_hash(anchors),
        "th0": th0.hex(),
    }
    return make_envelope(sid, ctr, body, sk_mac)

def rotation_commit(sk_mac: bytes, sid: str, th0: bytes,
                    P_A: np.ndarray, P_B: np.ndarray, R: np.ndarray, ctr: int) -> Dict[str, Any]:
    def hmat(m: np.ndarray) -> str:
        h = hashlib.sha256(); h.update(m.astype("float32").tobytes()); return h.hexdigest()[:16]
    body = {
        "type": "ROTATION_COMMIT",
        "P_A": hmat(P_A), "P_B": hmat(P_B), "R": hmat(R),
        "th0": th0.hex(),
    }
    return make_envelope(sid, ctr, body, sk_mac)


# =============== Demo: Mutual ID check & envelopes ===============

def simulate_id_check() -> Dict[str, Any]:
    # Keys
    ikA_priv, ikA_pub = generate_identity_keypair()
    ikB_priv, ikB_pub = generate_identity_keypair()
    ekA_priv, ekA_pub = generate_ephemeral_keypair()
    ekB_priv, ekB_pub = generate_ephemeral_keypair()

    # Nonces
    nonceA = sha256(b"nonceA" + time.time_ns().to_bytes(8, "big"))[:32]
    nonceB = sha256(b"nonceB" + time.time_ns().to_bytes(8, "big"))[:32]

    # Fingerprints
    ikA_fpr = pubkey_fingerprint(ikA_pub)
    ikB_fpr = pubkey_fingerprint(ikB_pub)

    # Canonical context for th0
    context = {
        "ver": "LLMHS-0.3",
        "nonceA": b64(nonceA),
        "nonceB": b64(nonceB),
        "ikA_fpr": ikA_fpr,
        "ikB_fpr": ikB_fpr,
        "ekA_pub": b64(ekA_pub),
        "ekB_pub": b64(ekB_pub),
        "model_meta_A": {"model": "text-embedding-3-large", "ver": "3", "dim_hint": "512..1024"},
        "model_meta_B": {"model": "text-embedding-3-small", "ver": "3"},
        "policy": {"anchor_policy": "real-phrases:v1"},
    }
    th0 = compute_th0(context)

    # Mutual signatures
    sigA = sign_idproof(ikA_priv, th0, b"LLMHSP/ID-A")
    sigB = sign_idproof(ikB_priv, th0, b"LLMHSP/ID-B")
    assert verify_idproof(ikA_pub, sigA, th0, b"LLMHSP/ID-A")
    assert verify_idproof(ikB_pub, sigB, th0, b"LLMHSP/ID-B")

    # Session keys
    sk_enc_A, sk_mac_A = derive_session_keys(ekA_priv, ekB_pub, nonceA, nonceB, ikA_fpr, ikB_fpr)
    sk_enc_B, sk_mac_B = derive_session_keys(ekB_priv, ekA_pub, nonceA, nonceB, ikA_fpr, ikB_fpr)
    assert sk_enc_A == sk_enc_B and sk_mac_A == sk_mac_B

    sid = session_id_from_th0(th0)

    # Example envelope
    body = {"action": "ANCHORS_COMMIT", "hash": sha256(b"anchors_example").hex()}
    env = make_envelope(sid, 1, body, sk_mac_A)
    assert verify_envelope(env, sk_mac_B)

    print("Simulation OK.")
    print("sid:", sid)
    print("env:", json.dumps(env, indent=2))

    return {
        "context": context,
        "th0_hex": th0.hex(),
        "sigA_b64": b64(sigA),
        "sigB_b64": b64(sigB),
        "sid": sid,
        "env": env,
        "sk_mac": b64(sk_mac_A),
    }


# =============== Optional: simple end-to-end alignment demo ===============

def demo_alignment_run(dim: int = 64, d: int = 32, n_anchors: int = 2000):
    """
    Demonstrates: negotiate anchors (synthetic), embed, PCA(d), Procrustes, commit rotation, evaluate.
    Uses synthetic models so it runs offline.
    """
    # ID check / keys
    out = simulate_id_check()
    sid = out["sid"]
    th0 = bytes.fromhex(out["th0_hex"])
    sk_mac = u64(out["sk_mac"])

    # Nonces for anchor negotiation display only
    nonceA_hex = out["context"]["nonceA"]
    nonceB_hex = out["context"]["nonceB"]
    nonceA = nonceA_hex  # hex b64 string, just for logs
    nonceB = nonceB_hex

    # Anchor negotiation (synthetic)
    anchors_res = negotiate_anchors_synthetic(n_anchors, nonceA, nonceB, sk_mac)
    anchors = anchors_res.anchors

    # Commit anchors
    ctr = 1
    env_anchors = anchors_commit(sk_mac, sid, th0, anchors, anchors_res.policy_id, ctr); ctr += 1
    assert verify_envelope(env_anchors, u64(out["sk_mac"]))

    # Models & embeddings
    A = SyntheticModelA(dim)
    B = SyntheticModelB(dim)
    XA, XB = A.embed(anchors), B.embed(anchors)

    ZA, P_A, mu_A = pca_top_d(XA, d)
    ZB, P_B, mu_B = pca_top_d(XB, d)
    R = orthogonal_procrustes(ZA, ZB)

    # Commit rotation
    env_rot = rotation_commit(sk_mac, sid, th0, P_A, P_B, R, ctr); ctr += 1
    assert verify_envelope(env_rot, u64(out["sk_mac"]))

    # Evaluate on random phrases (synthetic)
    test = [f"query-{i}" for i in range(100)]
    res = evaluate(A, B, SessionArtifacts(P_A, P_B, R, mu_A, mu_B,
                                           nonceA, nonceB, env_anchors["mac"], env_rot["mac"]), test)
    print("[Eval] cos_before=", round(res["cos_before"], 4), "cos_after=", round(res["cos_after"], 4))


# =============== Main ===============

if __name__ == "__main__":
    # Minimal simulation of ID check & envelope
    simulate_id_check()

    # Optional: uncomment to see alignment commit + evaluation flow with synthetic models
    # demo_alignment_run(dim=64, d=32, n_anchors=2000)
