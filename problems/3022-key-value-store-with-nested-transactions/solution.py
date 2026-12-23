from collections import defaultdict


class TransactionalStore:
    """In-memory key-value store with nested transactions."""

    def __init__(self):
        self.data = {}
        self.counts = defaultdict(int)
        self.tx_stack = []  # list of dicts: tx_id -> {key: prev_value_or_None}

    def _set_raw(self, key, value):
        old = self.data.get(key)
        if old is not None:
            self.counts[old] -= 1
            if self.counts[old] == 0:
                del self.counts[old]
        self.data[key] = value
        self.counts[value] += 1

    def _delete_raw(self, key):
        old = self.data.pop(key, None)
        if old is not None:
            self.counts[old] -= 1
            if self.counts[old] == 0:
                del self.counts[old]

    def set(self, key, value):
        old = self.data.get(key)
        if self.tx_stack:
            frame = self.tx_stack[-1]
            if key not in frame:
                frame[key] = old
        self._set_raw(key, value)

    def get(self, key):
        return self.data.get(key)

    def delete(self, key):
        if key not in self.data:
            return False
        old = self.data[key]
        if self.tx_stack:
            frame = self.tx_stack[-1]
            if key not in frame:
                frame[key] = old
        self._delete_raw(key)
        return True

    def count(self, value):
        return self.counts.get(value, 0)

    def begin(self):
        self.tx_stack.append({})
        return len(self.tx_stack)

    def commit(self):
        if not self.tx_stack:
            return False
        frame = self.tx_stack.pop()
        if self.tx_stack:
            parent = self.tx_stack[-1]
            for key, prev_val in frame.items():
                if key not in parent:
                    parent[key] = prev_val
        return True

    def abort(self):
        if not self.tx_stack:
            return False
        frame = self.tx_stack.pop()
        for key, prev_val in frame.items():
            if prev_val is None:
                self._delete_raw(key)
            else:
                self._set_raw(key, prev_val)
        return True