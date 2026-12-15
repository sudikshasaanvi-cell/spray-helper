"""Advice search over docs/.

`search()` is the original Qdrant hybrid (dense + BM25) index used by
eval_rag.py. `advice_for()` reads the matching guide section directly so the
shown excerpt is always about the predicted disease (the big NIPHM PDF has
mixed sections, and vector search alone sometimes returned the wrong one).
"""
import uuid
from pathlib import Path

DOCS_DIR = "docs"
DB_PATH = "qdrant_db"
COLLECTION = "advice"
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"
CHUNK_WORDS = 250
OVERLAP = 40
WEAK_SCORE = 0.01  # assumption: below this, advice is considered weak -> None

# Assumption: only quote a guide for a disease that guide really covers.
# class name -> (file in docs/, start heading, end heading or None)
ADVICE_SECTIONS = {
    "Tomato___Early_blight": (
        "early_blight.txt", "Management", None),
    "Tomato___Septoria_leaf_spot": (
        "septoria_leaf_spot.txt", "Integrated Disease Management",
        "Source of Information"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "leaf_curl_virus.txt", "Management", "Source of Information"),
    "Tomato___Bacterial_spot": (
        "tomato_ipm_niphm.txt", "Bacterial leaf spot\nChemical control",
        "Fusarium wilt"),
    "Tomato___Tomato_mosaic_virus": (
        "tomato_ipm_niphm.txt", "Mosaic Cultural practices",
        "Management of regional pests"),
}
MAX_WORDS = 160  # assumption: keep the quoted guide section readable on screen

_dense = None
_sparse = None
_client = None


def _embedders():
    """Load the embedding models only when the hybrid index is used."""
    from fastembed import TextEmbedding, SparseTextEmbedding
    global _dense, _sparse
    if _dense is None:
        _dense = TextEmbedding(model_name=DENSE_MODEL)
        _sparse = SparseTextEmbedding(model_name=SPARSE_MODEL)
    return _dense, _sparse


def client():
    from qdrant_client import QdrantClient
    global _client
    if _client is None:
        try:
            # Streamlit reruns in different threads; the flag avoids the local
            # Qdrant client's thread check. If another process holds the disk
            # lock, fall back to an in-memory index built from the same docs.
            _client = QdrantClient(path=DB_PATH,
                                   force_disable_check_same_thread=True)
        except Exception as exc:
            print(f"RAG: local Qdrant unavailable ({exc}); using memory")
            _client = QdrantClient(location=":memory:")
    return _client


def _chunks(text):
    words = text.split()
    out = []
    i = 0
    while i < len(words):
        chunk = words[i:i + CHUNK_WORDS]
        if not chunk:
            break
        out.append(" ".join(chunk))
        i += CHUNK_WORDS - OVERLAP
        if i >= len(words):
            break
    return out


def _read_docs():
    docs = []
    for p in sorted(Path(DOCS_DIR).glob("*.txt")):
        lines = p.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        source = lines[0].strip()
        body = "\n".join(lines[1:])
        for ch in _chunks(body):
            docs.append((ch, source, p.name))
    return docs


def build_index(force=False):
    from qdrant_client.models import (
        Distance, VectorParams, SparseVectorParams, PointStruct,
        SparseVector, Modifier,
    )
    c = client()
    collections = [x.name for x in c.get_collections().collections]
    if COLLECTION in collections and not force:
        info = c.get_collection(COLLECTION)
        if info.points_count and info.points_count > 0:
            return info.points_count
    # recreate
    try:
        c.delete_collection(COLLECTION)
    except Exception:
        pass
    c.create_collection(
        collection_name=COLLECTION,
        vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
    )
    docs = _read_docs()
    points = []
    # embed in batches
    texts = [d[0] for d in docs]
    dense, sparse = _embedders()
    dense_vecs = list(dense.embed(texts))
    sparse_vecs = list(sparse.embed(texts))
    for (ch, src, doc_name), dv, sv in zip(docs, dense_vecs, sparse_vecs):
        points.append(PointStruct(
            id=str(uuid.uuid4()),
            vector={
                "dense": dv.tolist() if hasattr(dv, "tolist") else list(dv),
                "sparse": SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist()),
            },
            payload={"text": ch, "source": src, "doc": doc_name},
        ))
    c.upsert(collection_name=COLLECTION, points=points)
    return len(points)


def _dense_vec(q):
    dense, _ = _embedders()
    return list(dense.embed([q]))[0].tolist()


def _sparse_vec(q):
    from qdrant_client.models import SparseVector
    _, sparse = _embedders()
    sv = list(sparse.embed([q]))[0]
    return SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())


def search(query, k=5, mode="hybrid", doc=None):
    from qdrant_client.models import (
        Filter, FieldCondition, MatchValue, Prefetch, FusionQuery, Fusion,
    )
    c = client()
    # ensure index
    try:
        info = c.get_collection(COLLECTION)
        if not info.points_count:
            build_index()
    except Exception:
        build_index()

    q_filter = None
    if doc is not None:
        q_filter = Filter(must=[
            FieldCondition(key="doc", match=MatchValue(value=doc))
        ])

    if mode == "dense":
        res = c.query_points(collection_name=COLLECTION, query=_dense_vec(query),
                             using="dense", limit=k, query_filter=q_filter)
        hits = res.points
    elif mode == "bm25":
        res = c.query_points(collection_name=COLLECTION, query=_sparse_vec(query),
                             using="sparse", limit=k, query_filter=q_filter)
        hits = res.points
    else:
        res = c.query_points(
            collection_name=COLLECTION,
            prefetch=[
                Prefetch(query=_dense_vec(query), using="dense", limit=k * 2),
                Prefetch(query=_sparse_vec(query), using="sparse", limit=k * 2),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=k,
            query_filter=q_filter,
        )
        hits = res.points

    out = []
    for h in hits:
        payload = h.payload or {}
        out.append({"text": payload.get("text", ""),
                    "source": payload.get("source", ""),
                    "doc": payload.get("doc", ""),
                    "score": float(h.score) if h.score is not None else 0.0})
    return out


def _normalise(text):
    text = text.replace("\u0000", " ")
    for bullet in ("\uf0b7", "\uf0a7", "\uf0d8", "\u2022"):
        text = text.replace(bullet, "-")
    lines = [ln.strip() for ln in text.splitlines()]
    # A line that is only a page number (e.g. "30") is PDF furniture, not advice.
    lines = [ln for ln in lines
             if ln and not (ln.isdigit() and len(ln) <= 3)]
    return "\n".join(lines)


def advice_for(disease_name):
    """Return one guide excerpt for the predicted disease, or None."""
    if not disease_name or disease_name not in ADVICE_SECTIONS:
        return None
    fname, start_needle, end_needle = ADVICE_SECTIONS[disease_name]
    path = Path(DOCS_DIR) / fname
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return None
    source = lines[0].strip()
    body = _normalise("\n".join(lines[1:]))
    start = body.find(start_needle)
    if start < 0:
        return None
    rest = body[start:]
    if end_needle:
        stop = rest.find(end_needle, len(start_needle))
        if stop >= 0:
            rest = rest[:stop]
    words = rest.split()
    text = " ".join(words[:MAX_WORDS])
    if len(words) > MAX_WORDS:
        text = text.rstrip(".,;:") + " ..."
    return [{"text": text, "source": source, "score": 1.0}]


if __name__ == "__main__":
    n = build_index(force=True)
    print("Indexed chunks:", n)
    # quick test
    r = search("tomato early blight management", k=3, mode="hybrid")
    for h in r:
        print(round(h["score"], 4), h["source"], h["text"][:80].replace("\n", " "))
