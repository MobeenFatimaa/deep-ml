import heapq


class RoomTracker:
    """User-hours per room and a live top-k of rooms by current listener count."""

    def __init__(self, k):
        self.k = k
        self.rooms = {}
        self.created = set()
        self.heap = []
        self.version = {}

    def _update_heap(self, room):
        data = self.rooms[room]
        listeners = len(data["users"])

        self.version[room] = self.version.get(room, 0) + 1

        if data["live"] and listeners > 0:
            heapq.heappush(
                self.heap,
                (-listeners, room, self.version[room])
            )

    def process(self, event):
        t, kind, room, user = event

        if kind == "create":
            if room in self.created:
                return False

            self.created.add(room)
            self.rooms[room] = {
                "live": True,
                "users": {},
                "seconds": 0
            }
            self.version[room] = 0
            return True

        if room not in self.rooms or not self.rooms[room]["live"]:
            return False

        data = self.rooms[room]

        if kind == "join":
            if user in data["users"]:
                return False

            data["users"][user] = t
            self._update_heap(room)
            return True

        if kind == "leave":
            if user not in data["users"]:
                return False

            start = data["users"].pop(user)
            data["seconds"] += t - start

            self._update_heap(room)
            return True

        if kind == "end":
            for start in data["users"].values():
                data["seconds"] += t - start

            data["users"].clear()
            data["live"] = False

            self._update_heap(room)
            return True

        return False

    def top_k(self):
        if self.k <= 0:
            return []

        result = []
        temp = []

        while self.heap and len(result) < self.k:
            item = heapq.heappop(self.heap)

            neg_count, room, version = item

            if version != self.version.get(room):
                continue

            data = self.rooms[room]

            if not data["live"] or not data["users"]:
                continue

            result.append((room, -neg_count))
            temp.append(item)

        for item in temp:
            heapq.heappush(self.heap, item)

        return result

    def user_hours(self, now):
        result = {}

        for room, data in self.rooms.items():
            seconds = data["seconds"]

            if data["live"]:
                for start in data["users"].values():
                    seconds += now - start

            result[room] = round(seconds / 3600, 4)

        return result