"""The KV-cache groups of vLLM's hybrid manager, which a model needs to lay out its buffers."""


def kv_groups(layer_types: list[str]) -> list[int]:
    """The KV-cache group of every layer, as vLLM's hybrid manager forms them.

    Mirrors vllm.v1.core.kv_cache_utils._get_kv_cache_groups_uniform_page_size:
    layers bucket by type in order of first appearance, the group size is the
    smallest bucket, and bucket layers[i::n] form the bucket's i-th group. The
    adapter checks the result against the page tables vLLM sends.
    """
    buckets: dict[str, list[int]] = {}
    for i, kind in enumerate(layer_types):
        buckets.setdefault(kind, []).append(i)
    size = min(len(b) for b in buckets.values())
    if max(len(b) for b in buckets.values()) < size * 1.5:
        size = max(len(b) for b in buckets.values())
    group_of = [0] * len(layer_types)
    first = 0
    for layers in buckets.values():
        n = -(-len(layers) // size)
        for g in range(n):
            for i in layers[g::n]:
                group_of[i] = first + g
        first += n
    return group_of
