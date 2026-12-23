class ListIterator:
    """Iterator over a list that can save and restore its position."""

    def __init__(self, items):
        self.items = items
        self.pos = 0

    def has_next(self):
        return self.pos < len(self.items)

    def next(self):
        if not self.has_next():
            raise StopIteration
        item = self.items[self.pos]
        self.pos += 1
        return item

    def get_state(self):
        return {"pos": self.pos}

    def set_state(self, state):
        pos = state["pos"]
        if pos < 0:
            pos = 0
        elif pos > len(self.items):
            pos = len(self.items)
        self.pos = pos


class ChainIterator:
    """Iterator over a list of iterators, one after another, with the same four methods."""

    def __init__(self, iterators):
        self.iterators = list(iterators)
        self.current = 0

    def _advance(self):
        while self.current < len(self.iterators) and not self.iterators[self.current].has_next():
            self.current += 1

    def has_next(self):
        self._advance()
        return self.current < len(self.iterators)

    def next(self):
        if not self.has_next():
            raise StopIteration
        return self.iterators[self.current].next()

    def get_state(self):
        return {
            "current": self.current,
            "children": [it.get_state() for it in self.iterators],
        }

    def set_state(self, state):
        children_states = state["children"]
        for it, child_state in zip(self.iterators, children_states):
            it.set_state(child_state)
        current = state["current"]
        if current < 0:
            current = 0
        elif current > len(self.iterators):
            current = len(self.iterators)
        self.current = current