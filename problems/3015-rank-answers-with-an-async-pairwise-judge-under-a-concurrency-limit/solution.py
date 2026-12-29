import asyncio


async def rank_answers(
    answers: list,
    compare,
    max_concurrent: int,
    max_retries: int = 1,
    cache: dict = None,
) -> dict:
    """Rank answers by round-robin wins from an async pairwise judge, with bounded concurrency."""
    if cache is None:
        cache = {}

    wins = {ans: 0 for ans in answers}
    calls = 0
    undecided = 0

    n = len(answers)
    if n < 2:
        return {
            "ranking": list(answers),
            "wins": [wins[ans] for ans in answers],
            "calls": 0,
            "undecided": 0,
        }

    semaphore = asyncio.Semaphore(max_concurrent)
    lock = asyncio.Lock()

    async def judge_pair(a: str, b: str):
        nonlocal calls, undecided

        key = (a, b) if a < b else (b, a)
        if key in cache:
            return cache[key]

        attempts = 1 + max(0, max_retries)
        for _ in range(attempts):
            async with semaphore:
                async with lock:
                    calls += 1
                try:
                    winner = await compare(a, b)
                except Exception:
                    continue

                async with lock:
                    cache[key] = winner
                return winner

        async with lock:
            undecided += 1
        return None

    pairs = [(answers[i], answers[j]) for i in range(n) for j in range(i + 1, n)]
    winners = await asyncio.gather(*(judge_pair(a, b) for a, b in pairs))

    for winner in winners:
        if winner in wins:
            wins[winner] += 1

    ranking = sorted(range(n), key=lambda i: (-wins[answers[i]], i))
    ranked_answers = [answers[i] for i in ranking]
    ranked_wins = [wins[ans] for ans in ranked_answers]

    return {
        "ranking": ranked_answers,
        "wins": ranked_wins,
        "calls": calls,
        "undecided": undecided,
    }