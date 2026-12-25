from collections import deque


def run_engine(model, requests, num_slots, eos_id, dynamic=True):
    """Decode every request on a fixed number of slots; return the outputs and the model call count."""
    if not requests:
        return {"outputs": {}, "model_calls": 0}

    queue = deque(requests)
    slots = [None] * num_slots
    outputs = {}
    model_calls = 0

    def _finish(req_state, reason):
        outputs[req_state["id"]] = {
            "tokens": list(req_state["tokens"]),
            "finish_reason": reason,
            "finish_step": model_calls,
        }

    def _fill_slots():
        for i in range(num_slots):
            if slots[i] is not None:
                continue
            while queue:
                req = queue.popleft()
                max_new = req["max_new_tokens"]
                if max_new == 0:
                    outputs[req["id"]] = {
                        "tokens": [],
                        "finish_reason": "length",
                        "finish_step": model_calls,
                    }
                    continue
                slots[i] = {
                    "id": req["id"],
                    "seq": list(req["prompt"]),
                    "tokens": [],
                    "max_new_tokens": max_new,
                    "stop": [list(s) for s in req.get("stop") or []],
                }
                break

    while True:
        # 1. Fill
        if dynamic or all(slot is None for slot in slots):
            _fill_slots()

        # 2. End when no slot is occupied
        occupied_indices = [i for i, slot in enumerate(slots) if slot is not None]
        if not occupied_indices:
            break

        # 3. Step
        batch = [slots[i]["seq"] for i in occupied_indices]
        next_tokens = model(batch)
        model_calls += 1

        # 4. Update & 5. Free finished slots
        for idx, token in zip(occupied_indices, next_tokens):
            state = slots[idx]
            if token == eos_id:
                _finish(state, "eos")
                slots[idx] = None
                continue

            state["seq"].append(token)
            state["tokens"].append(token)

            gen = state["tokens"]
            matched_stops = [
                s for s in state["stop"]
                if len(s) <= len(gen) and gen[-len(s):] == s
            ]
            if matched_stops:
                longest = max(matched_stops, key=len)
                del state["tokens"][-len(longest):]
                _finish(state, "stop")
                slots[idx] = None
                continue

            if len(state["tokens"]) >= state["max_new_tokens"]:
                _finish(state, "length")
                slots[idx] = None

    return {"outputs": outputs, "model_calls": model_calls}