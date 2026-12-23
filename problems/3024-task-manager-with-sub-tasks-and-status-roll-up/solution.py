from collections import deque


class _TaskNode:
    __slots__ = ("id", "name", "parent", "children", "done", "total_leaves", "done_leaves")

    def __init__(self, task_id, name, parent=None):
        self.id = task_id
        self.name = name
        self.parent = parent
        self.children = set()
        self.done = False
        self.total_leaves = 1
        self.done_leaves = 0


class TaskManager:
    """Tracker for tasks with sub-tasks to any depth."""

    def __init__(self):
        self.tasks = {}
        self.roots = set()
        self._next_id = 1

    def _recompute_node(self, node):
        if not node.children:
            node.total_leaves = 1
            node.done_leaves = 1 if node.done else 0
        else:
            total = 0
            done_cnt = 0
            for cid in node.children:
                child = self.tasks[cid]
                total += child.total_leaves
                done_cnt += child.done_leaves
            node.total_leaves = total
            node.done_leaves = done_cnt
            node.done = (total > 0 and done_cnt == total)

    def _propagate_up(self, start_id):
        curr_id = start_id
        while curr_id is not None:
            node = self.tasks[curr_id]
            self._recompute_node(node)
            curr_id = node.parent

    def _collect_subtree(self, root_id):
        visited = []
        stack = [root_id]
        while stack:
            tid = stack.pop()
            visited.append(tid)
            node = self.tasks[tid]
            stack.extend(node.children)
        return visited

    def add(self, name, parent=None):
        if parent is not None and parent not in self.tasks:
            return None

        task_id = self._next_id
        self._next_id += 1

        node = _TaskNode(task_id, name, parent=parent)
        self.tasks[task_id] = node

        if parent is None:
            self.roots.add(task_id)
        else:
            parent_node = self.tasks[parent]
            parent_node.children.add(task_id)
            self._propagate_up(parent)

        return task_id

    def _set_subtree_leaves(self, root_id, done_value):
        if root_id not in self.tasks:
            return False

        subtree = self._collect_subtree(root_id)
        # Process leaves first, then internal nodes bottom-up via reverse post-order.
        order = []
        stack = [(root_id, False)]
        while stack:
            tid, seen = stack.pop()
            if seen:
                order.append(tid)
            else:
                stack.append((tid, True))
                for cid in self.tasks[tid].children:
                    stack.append((cid, False))

        for tid in order:
            node = self.tasks[tid]
            if not node.children:
                node.done = done_value
                node.total_leaves = 1
                node.done_leaves = 1 if done_value else 0
            else:
                self._recompute_node(node)

        parent_id = self.tasks[root_id].parent
        if parent_id is not None:
            self._propagate_up(parent_id)

        return True

    def complete(self, task_id):
        return self._set_subtree_leaves(task_id, True)

    def reopen(self, task_id):
        return self._set_subtree_leaves(task_id, False)

    def delete(self, task_id):
        if task_id not in self.tasks:
            return 0

        node = self.tasks[task_id]
        old_parent = node.parent

        if old_parent is None:
            self.roots.discard(task_id)
        else:
            self.tasks[old_parent].children.discard(task_id)

        subtree = self._collect_subtree(task_id)
        for tid in subtree:
            del self.tasks[tid]

        if old_parent is not None:
            self._propagate_up(old_parent)

        return len(subtree)

    def move(self, task_id, new_parent):
        if task_id not in self.tasks:
            return False
        if new_parent is not None and new_parent not in self.tasks:
            return False
        if task_id == new_parent:
            return False

        # Iterative ancestor walk to prevent cycles.
        curr = new_parent
        while curr is not None:
            if curr == task_id:
                return False
            curr = self.tasks[curr].parent

        node = self.tasks[task_id]
        old_parent = node.parent
        if old_parent == new_parent:
            return True

        # Detach
        if old_parent is None:
            self.roots.discard(task_id)
        else:
            self.tasks[old_parent].children.discard(task_id)

        # Attach
        node.parent = new_parent
        if new_parent is None:
            self.roots.add(task_id)
        else:
            self.tasks[new_parent].children.add(task_id)

        if old_parent is not None:
            self._propagate_up(old_parent)
        if new_parent is not None:
            self._propagate_up(new_parent)

        return True

    def is_done(self, task_id):
        node = self.tasks.get(task_id)
        if node is None:
            return None
        return node.done

    def progress(self, task_id):
        node = self.tasks.get(task_id)
        if node is None:
            return None
        return (node.done_leaves, node.total_leaves)

    def open_leaves(self, task_id=None):
        if task_id is None:
            candidate_ids = sorted(self.tasks.keys())
            return [
                self.tasks[tid].name
                for tid in candidate_ids
                if not self.tasks[tid].children and not self.tasks[tid].done
            ]

        if task_id not in self.tasks:
            return []

        subtree = self._collect_subtree(task_id)
        subtree.sort()
        return [
            self.tasks[tid].name
            for tid in subtree
            if not self.tasks[tid].children and not self.tasks[tid].done
        ]