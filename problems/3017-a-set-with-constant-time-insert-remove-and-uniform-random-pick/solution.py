import random


class RandomPickSet:
    """Distinct values with O(1) insert, remove and uniform random pick."""

    def __init__(self, rng):
        self.rng = rng
        self.values = []
        self.positions = {}

    def insert(self, x):
        if x in self.positions:
            return False

        self.positions[x] = len(self.values)
        self.values.append(x)

        return True

    def remove(self, x):
        if x not in self.positions:
            return False

        index = self.positions[x]
        last_value = self.values[-1]

        self.values[index] = last_value
        self.positions[last_value] = index

        self.values.pop()
        del self.positions[x]

        return True

    def pick(self):
        if not self.values:
            return None

        index = self.rng.randrange(len(self.values))
        return self.values[index]

    def items(self):
        return self.values.copy()

    def __len__(self):
        return len(self.values)

    def __contains__(self, x):
        return x in self.positions