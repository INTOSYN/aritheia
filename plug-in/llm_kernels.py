def window_sdpa(torch, query, key, value):
    positions = torch.arange(query.shape[-2], device=query.device)
    distance = positions[:, None] - positions[None, :]
    mask = (distance >= 0) & (distance < 2)
    return torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask)


def paged_tail(torch, cache, table, length):
    page_size = cache.shape[1]
    positions = torch.arange(max(0, length - 2), length, device=cache.device)
    physical_pages = table[positions // page_size]
    return cache[physical_pages, positions % page_size]


def grouped_gemm(torch, tokens, weights, routes):
    output = tokens.new_empty((tokens.shape[0], weights.shape[-1]))
    for expert in range(weights.shape[0]):
        indices = torch.where(routes == expert)[0]
        output.index_copy_(0, indices, tokens.index_select(0, indices) @ weights[expert])
    return output


def int4_dequant(torch, packed, scales, width, group):
    pairs = torch.stack((packed & 15, packed >> 4), dim=-1)
    codes = pairs.flatten(start_dim=1)[:, :width].to(torch.int16)
    signed = (codes ^ 8) - 8
    columns = torch.arange(width, device=packed.device)
    return signed.to(scales.dtype) * scales[:, columns // group]
