from collections import deque
from math import ceil


class CompoundRateLimiter:

    def __init__(self, rules):
        self.rules = rules
        self.budgets = {}

    def _get_key(self, rule, user, url):
        if rule["per"] == "user":
            return (rule["name"], user)
        elif rule["per"] == "url":
            return (rule["name"], url)
        return (rule["name"], "all")

    def _get_usage(self, rule, key, t):
        if key not in self.budgets:
            self.budgets[key] = deque()

        queue = self.budgets[key]

        while queue and queue[0][0] <= t - rule["window"]:
            queue.popleft()

        return sum(cost for _, cost in queue)

    def _get_cost(self, rule, size):
        if rule["unit"] is None:
            return 1
        return ceil(size / rule["unit"])

    def allow(self, t, user, url, size=1):
        matching = []

        for rule in self.rules:
            if url.startswith(rule["prefix"]):
                key = self._get_key(rule, user, url)
                cost = self._get_cost(rule, size)
                usage = self._get_usage(rule, key, t)

                if usage + cost > rule["limit"]:
                    return False, rule["name"]

                matching.append((key, cost))

        for key, cost in matching:
            self.budgets[key].append((t, cost))

        return True, None

    def remaining(self, t, user, url):
        result = {}

        for rule in self.rules:
            if url.startswith(rule["prefix"]):
                key = self._get_key(rule, user, url)
                usage = self._get_usage(rule, key, t)

                result[rule["name"]] = rule["limit"] - usage

        return result