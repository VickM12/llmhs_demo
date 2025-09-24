from __future__ import annotations
import os, json, hmac, hashlib, secrets, dataclasses
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
import math
import time

def b64(x: bytes) -> str:
    import base64
    return base64.b64encode(x).decode("ascii")

def hmac_sha256(key: bytes, *parts: bytes) -> str:
    m = hmac.new(key, digestmod=hashlib.sha256)
    for p in parts:
        m.update(p)
    return b64(m.digest())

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
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ VT
    return R

@dataclass
class ClientHello:
    protocol: str = "LLMHS-v0.3"
    nonce: str = dataclasses.field(default_factory=lambda: secrets.token_hex(16))

@dataclass
class ServerHello:
    protocol: str = "LLMHS-v0.3"
    nonce: str = dataclasses.field(default_factory=lambda: secrets.token_hex(16))
    anchor_policy: str = "synthetic-seed:v1"

# --- Real providers ----------------------------------------------------------
from typing import List
import math
import time

class OpenAIEmbedder:
    """
    Thin wrapper around OpenAI embeddings.
    Reads key from env: OPENAI_API_KEY
    """
    def __init__(self, model: str, batch_size: int = 128, max_retries: int = 5):
        from openai import OpenAI
        self.client = OpenAI()  # uses env OPENAI_API_KEY
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries

    def embed(self, texts: List[str]):
        import numpy as np
        vecs = []
        # batch for throughput and to avoid payload limits
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i+self.batch_size]
            print(f"[Embed:{self.model}] Batch {i//self.batch_size+1}/"
                f"{math.ceil(len(texts)/self.batch_size)} "
                f"({len(chunk)} texts)")
            # simple backoff on transient errors/rate limits
            for attempt in range(self.max_retries):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=chunk)
                    vecs.extend([d.embedding for d in resp.data])
                    break
                except Exception as e:
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt * 0.5)
        return np.array(vecs, dtype=float)

class SyntheticModelA:
    def __init__(self, dim: int):
        self.dim = dim
    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for i,t in enumerate(texts):
            s = int(hashlib.sha256(t.encode()).hexdigest()[:16],16)%(2**32)
            r = np.random.default_rng(s)
            out[i]=r.normal(0,1,self.dim)
        return out

class SyntheticModelB:
    def __init__(self, dim:int):
        self.dim=dim
        rng=np.random.default_rng(37)
        Q,_=np.linalg.qr(rng.normal(size=(dim,dim)))
        self.Q=Q
    def embed(self,texts:List[str])->np.ndarray:
        base=SyntheticModelA(self.dim).embed(texts)
        rng=np.random.default_rng(99)
        return base@self.Q+0.05*rng.normal(size=base.shape)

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

class HandshakeSession:
    def __init__(self,key:bytes): self.key=key
    def negotiate(self,modelA,modelB,anchors:List[str],d:int)->SessionArtifacts:
        ch,sh=ClientHello(),ServerHello()
        XA, XB = modelA.embed(anchors), modelB.embed(anchors)
        ZA, PA, muA = pca_top_d(XA,d)
        ZB, PB, muB = pca_top_d(XB,d)
        R=orthogonal_procrustes(ZA,ZB)
        header=json.dumps({"protocol":ch.protocol,"anchor_policy":sh.anchor_policy,"dim":d}).encode()
        nonces=(ch.nonce+"|"+sh.nonce).encode()
        body=json.dumps({"P_A_shape":PA.shape,"P_B_shape":PB.shape}).encode()
        R_bytes=R.astype("float32").tobytes()
        h=hmac_sha256(self.key,nonces,header,body,R_bytes)
        return SessionArtifacts(PA,PB,R,muA,muB,ch.nonce,sh.nonce,h,h)

def evaluate(modelA,modelB,art:SessionArtifacts,texts:List[str])->Dict[str,float]:
    XA, XB = modelA.embed(texts), modelB.embed(texts)
    ZA=(XA-art.mu_A)@art.P_A
    ZB=(XB-art.mu_B)@art.P_B
    cos_before=cosine_sim(ZA,ZB).mean()
    cos_after=cosine_sim(ZA@art.R,ZB).mean()
    return {"cos_before":float(cos_before),"cos_after":float(cos_after)}

def translate_A_to_B(xA:np.ndarray,art:SessionArtifacts)->np.ndarray:
    zA=(xA-art.mu_A)@art.P_A
    zB=zA@art.R
    return zB@art.P_B.T+art.mu_B

def build_B_index(modelB, docs: List[str], art) -> Dict[str, np.ndarray]:
    """Precompute reconciled-space vectors for B-side documents."""
    XB = modelB.embed(docs)
    ZB = (XB - art.mu_B) @ art.P_B
    # Normalize once for cosine
    ZB = ZB / (np.linalg.norm(ZB, axis=1, keepdims=True) + 1e-12)
    return {"docs": np.array(docs, dtype=object), "ZB": ZB}

def query_from_A(modelA, query: str, art, index: Dict[str, np.ndarray], topk: int = 5):
    """Compare BEFORE vs AFTER alignment rankings for a single A-side query."""
    xA = modelA.embed([query])[0]
    zA  = (xA - art.mu_A) @ art.P_A
    zA  = zA / (np.linalg.norm(zA) + 1e-12)

    zAm = (zA @ art.R)
    zAm = zAm / (np.linalg.norm(zAm) + 1e-12)

    sims_before = index["ZB"] @ zA
    sims_after  = index["ZB"] @ zAm

    order_before = np.argsort(-sims_before)[:topk]
    order_after  = np.argsort(-sims_after)[:topk]

    top_before = [(str(index["docs"][i]), float(sims_before[i])) for i in order_before]
    top_after  = [(str(index["docs"][i]), float(sims_after[i]))  for i in order_after]
    return {"query": query, "top_before": top_before, "top_after": top_after}