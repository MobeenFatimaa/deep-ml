from collections import Counter


def _strip_scheme(url):
    if "://" in url:
        return url.split("://", 1)[1]
    return url


def _domain_of(url):
    host_and_rest = _strip_scheme(url)
    return host_and_rest.split("/", 1)[0]


def keep_top_pages(pages, token_budget):
    """Select highest-scoring pages within token_budget, stopping at the first that exceeds it."""
    ranked = sorted(pages, key=lambda item: (-item[1], item[0]))
    kept = []
    used_tokens = 0
    for page_id, _score, n_tokens in ranked:
        if used_tokens + n_tokens > token_budget:
            break
        used_tokens += n_tokens
        kept.append(page_id)
    return kept


def math_domains(urls, collected, threshold=0.10):
    """Return sorted domains whose collected share in urls is strictly greater than threshold."""
    total_by_domain = Counter()
    for url in urls:
        total_by_domain[_domain_of(url)] += 1

    collected_by_domain = Counter()
    for url in collected:
        collected_by_domain[_domain_of(url)] += 1

    result = [
        domain
        for domain, total in total_by_domain.items()
        if total > 0 and (collected_by_domain[domain] / total) > threshold
    ]
    return sorted(result)


def new_seed_pages(urls, collected, math_prefixes):
    """Return sorted uncollected URLs whose schemeless form matches any math_prefix."""
    collected_set = set(collected)
    prefixes = tuple(math_prefixes)
    seeds = {
        url
        for url in urls
        if url not in collected_set and _strip_scheme(url).startswith(prefixes)
    }
    return sorted(seeds)


def already_collected_share(previous, current):
    """Return the fraction of current items present in previous; raise ValueError if current is empty."""
    current_items = list(current)
    if not current_items:
        raise ValueError("current must not be empty.")
    prev_set = set(previous)
    overlap = sum(1 for item in current_items if item in prev_set)
    return float(overlap) / float(len(current_items))