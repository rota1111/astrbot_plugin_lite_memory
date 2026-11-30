"""Local cosine search with model-scoped, fingerprinted persistent embeddings."""

import asyncio
import hashlib
import json
import math


class IndexNotReady(RuntimeError):
    """Eligible memories exist, but none have vectors in this model namespace."""


def unit(vector):
    if not isinstance(vector, (list, tuple)) or not vector:
        raise ValueError("向量不能为空")
    if any(
        isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
        for v in vector
    ):
        raise ValueError("向量必须由有限数字组成")
    norm = math.sqrt(sum(float(v) * float(v) for v in vector))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("向量模长无效")
    return [float(v) / norm for v in vector]


def namespace(provider):
    config = getattr(provider, "provider_config", {})
    # Include endpoint/model/dimensions, never credentials. Same ID alone is insufficient.
    values = {
        k: config.get(k)
        for k in (
            "id",
            "type",
            "embedding_api_base",
            "api_base",
            "embedding_model",
            "model",
            "embedding_dimensions",
            "embedding_dimensions_mode",
        )
    }
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


class Semantic:
    def __init__(self, store, get_provider, config):
        self.store, self.get_provider, self.config = store, get_provider, config
        self.index_lock = asyncio.Lock()

    def provider(self):
        provider = self.get_provider()
        if provider is None or not callable(getattr(provider, "get_embedding", None)):
            raise RuntimeError("请配置有效的 embedding_provider_id")
        return provider

    async def index(self, limit=16):
        if self.index_lock.locked():
            return 0
        async with self.index_lock:
            provider = self.provider()
            space = namespace(provider)
            rows = await asyncio.to_thread(self.store.unindexed, space, limit)
            count = 0
            # Single calls keep compatibility with all AstrBot embedding adapters.
            for row in rows:
                vector = unit(
                    await asyncio.wait_for(
                        provider.get_embedding(row["content"]),
                        float(self.config.get("embedding_index_timeout", 20)),
                    )
                )
                count += await asyncio.to_thread(
                    self.store.save_vector, row, space, vector
                )
            return count

    async def search(self, query, *, limit=6, historical=False, subject=None):
        if not query.strip():
            return []
        provider = self.provider()
        space = namespace(provider)

        async def retrieve():
            eligible, indexed = await asyncio.to_thread(
                self.store.index_coverage, space, historical=historical, subject=subject
            )
            if eligible and not indexed:
                raise IndexNotReady("等待有效记忆索引")
            vector = unit(await provider.get_embedding(query[:2000]))
            return await asyncio.to_thread(
                self.store.vector_search,
                space,
                vector,
                limit=limit,
                historical=historical,
                subject=subject,
                minimum=float(self.config.get("semantic_min_similarity", 0.45)),
            )

        return await asyncio.wait_for(
            retrieve(), float(self.config.get("retrieval_timeout", 1))
        )
