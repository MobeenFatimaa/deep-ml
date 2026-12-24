PRICE = {
    "road": [4, 7, 12],
    "air": [9, 15, 30]
}


def parcel_model(x, do=None):
    """Trace for x = (weight, carrier, budget)."""
    do = do or {}
    weight, carrier, budget = x

    size = do["size"] if "size" in do else (
        0 if weight <= 2 else (1 if weight <= 10 else 2)
    )

    price = do["price"] if "price" in do else PRICE[carrier][size]

    O = "ship" if price <= budget else "hold"

    return {"size": size, "price": price, "O": O}


def interchange_output(run, base, source, variable, output="O"):
    source_trace = run(source)
    forced_value = source_trace[variable]

    base_trace = run(base, do={variable: forced_value})

    return base_trace[output]


def pair_diagnostics(run, base, source, target, competitor, output="O"):
    base_trace = run(base)
    source_trace = run(source)

    target_differs = (
        base_trace[target] != source_trace[target]
    )

    target_output = interchange_output(
        run, base, source, target, output
    )

    output_changes = (
        target_output != base_trace[output]
    )

    competitor_differs = (
        base_trace[competitor] != source_trace[competitor]
    )

    competitor_output = interchange_output(
        run, base, source, competitor, output
    )

    competitor_output_changes = (
        competitor_output != base_trace[output]
    )

    distinguishes = (
        target_output != competitor_output
    )

    return {
        "target_differs": bool(target_differs),
        "output_changes": bool(output_changes),
        "competitor_differs": bool(competitor_differs),
        "competitor_output_changes": bool(competitor_output_changes),
        "distinguishes": bool(distinguishes)
    }


def dataset_diagnostics(run, pairs, target, competitor, output="O"):
    if not pairs:
        raise ValueError("pairs must not be empty")

    keys = [
        "target_differs",
        "output_changes",
        "competitor_differs",
        "competitor_output_changes",
        "distinguishes"
    ]

    counts = {key: 0 for key in keys}
    usable = 0

    for base, source in pairs:
        diagnostics = pair_diagnostics(
            run, base, source, target, competitor, output
        )

        for key in keys:
            if diagnostics[key]:
                counts[key] += 1

        if (
            diagnostics["target_differs"]
            and diagnostics["output_changes"]
            and diagnostics["distinguishes"]
        ):
            usable += 1

    total = len(pairs)

    result = {
        key: round(counts[key] / total, 4)
        for key in keys
    }

    result["usable"] = round(usable / total, 4)

    return result