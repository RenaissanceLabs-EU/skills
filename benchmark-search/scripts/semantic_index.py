"""Optional local dense retrieval. Imported only for embed/search --semantic."""
import hashlib
import json
from pathlib import Path
from functools import lru_cache


def dependencies():
    try:
        import numpy as np
        from model2vec import StaticModel
    except ImportError as exc:
        raise RuntimeError("Semantic search needs optional numpy + model2vec. Run: uv run --with numpy --with model2vec scripts/benchmarks.py [options] embed (or install numpy model2vec). Keyword search is dependency-free.") from exc
    return np, StaticModel


def fingerprint(con):
    values = [row[0] for row in con.execute("SELECT manifest FROM sources ORDER BY id")]
    values.extend(row[0] for row in con.execute("SELECT value FROM meta WHERE key IN ('schema_version','evaluation_profile_sha256') ORDER BY key"))
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


@lru_cache(maxsize=2)
def load_model(name):
    _, StaticModel = dependencies()
    return StaticModel.from_pretrained(name)


def embed(con, db, model_name, batch_size=256):
    np, StaticModel = dependencies()
    model = load_model(model_name)
    rows = con.execute("SELECT rid,record FROM benchmarks ORDER BY rid").fetchall()
    texts, ids = [], []
    for row in rows:
        r = json.loads(row[1])
        ids.append(row[0])
        ev = r.get("evaluation", {})
        texts.append(" | ".join([r["name"], r.get("description", "")[:1800], " ".join(r.get("tasks", [])), " ".join(r.get("domains", [])), " ".join(r.get("languages", [])), " ".join(ev.get("capabilities", [])), " ".join(ev.get("use_cases", [])), "evaluation target: " + str(ev.get("target", "unknown"))]))
    matrices = []
    for start in range(0, len(texts), batch_size):
        matrices.append(model.encode(texts[start:start + batch_size]))
    vectors = np.concatenate(matrices).astype(np.float32)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    path = Path(str(db) + ".vectors.npz")
    meta = {"model": model_name, "fingerprint": fingerprint(con), "records": len(ids), "dimensions": int(vectors.shape[1]), "method": "L2-normalized model2vec static embeddings; cosine similarities are not calibrated probabilities"}
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, vectors=vectors.astype(np.float16), ids=np.asarray(ids, dtype=np.int64), metadata=np.asarray(json.dumps(meta)))
    temp.replace(path)
    return {"path": str(path), **meta}


def rank(con, db, query, allowed_ids, limit=1000):
    np, StaticModel = dependencies()
    path = Path(str(db) + ".vectors.npz")
    if not path.exists():
        raise ValueError("No semantic index. Run embed first with this --db path.")
    with np.load(path, allow_pickle=False) as index:
        meta = json.loads(str(index["metadata"]))
        if meta["fingerprint"] != fingerprint(con):
            raise ValueError("Semantic index is stale after a catalog change. Run embed again.")
        vectors = index["vectors"].astype(np.float32)
        ids = index["ids"]
    model = load_model(meta["model"])
    q = np.asarray(model.encode([query]), dtype=np.float32)[0]
    q /= max(float(np.linalg.norm(q)), 1e-12)
    scores = vectors @ q
    mask = np.isin(ids, list(allowed_ids))
    selected = np.flatnonzero(mask)
    order = selected[np.argsort(-scores[selected], kind="stable")[:limit]]
    return [(int(ids[i]), float(scores[i])) for i in order], meta
