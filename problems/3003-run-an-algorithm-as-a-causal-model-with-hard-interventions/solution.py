def evaluation_order(model):
    """Variable names with parents before children; ties go to the smallest name."""

    for name, (parents, mechanism) in model.items():
        for parent in parents:
            if parent not in model:
                raise ValueError("Unknown parent: " + parent)

    remaining = set(model.keys())
    placed = set()
    order = []

    while remaining:
        ready = sorted(
            name for name in remaining
            if all(parent in placed for parent in model[name][0])
        )

        if not ready:
            raise ValueError("Cycle detected in model")

        name = ready[0]

        order.append(name)
        placed.add(name)
        remaining.remove(name)

    return order


def run_model(model, inputs, interventions=None):
    """Run the causal model with optional hard interventions."""

    if interventions is None:
        interventions = {}

    order = evaluation_order(model)

    for name in interventions:
        if name not in model:
            raise ValueError("Unknown intervention variable: " + name)

    input_names = {
        name for name, (parents, mechanism) in model.items()
        if not parents and mechanism is None
    }

    for name in inputs:
        if name not in input_names:
            raise ValueError("Invalid input variable: " + name)

    for name in input_names:
        if name not in inputs and name not in interventions:
            raise ValueError("Missing input variable: " + name)

    trace = {}

    for name in order:
        parents, mechanism = model[name]

        if name in interventions:
            trace[name] = interventions[name]

        elif mechanism is None:
            trace[name] = inputs[name]

        else:
            parent_values = [trace[parent] for parent in parents]
            trace[name] = mechanism(*parent_values)

    return trace


def intervention_effects(model, inputs, interventions):
    """Return variables whose values change after intervention."""

    before = run_model(model, inputs)
    after = run_model(model, inputs, interventions)

    effects = {}

    for name in evaluation_order(model):
        if before[name] != after[name]:
            effects[name] = (before[name], after[name])

    return effects