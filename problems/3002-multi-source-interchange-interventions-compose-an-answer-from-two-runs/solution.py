import numpy as np


def run(model, subject, relation, patch=None):
    """Forward pass with optional patched sites."""

    patch = patch or {}

    valid_sites = {"subject", "relation", "pair"}

    if not set(patch).issubset(valid_sites):
        raise ValueError("Invalid site name")

    subject_vec = np.array(model["subject_codes"][relation][subject], dtype=float)
    relation_vec = np.array(model["relation_codes"][relation], dtype=float)

    if "subject" in patch:
        subject_vec = np.array(patch["subject"], dtype=float)

    if "relation" in patch:
        relation_vec = np.array(patch["relation"], dtype=float)

    pair_vec = np.outer(subject_vec, relation_vec).ravel()

    if "pair" in patch:
        pair_vec = np.array(patch["pair"], dtype=float)

    logits = np.array(model["readout"], dtype=float) @ pair_vec
    answer = int(np.argmax(logits))

    def clean(values):
        return [
            0.0 if round(float(x), 4) == 0 else round(float(x), 4)
            for x in values
        ]

    return {
        "subject": clean(subject_vec),
        "relation": clean(relation_vec),
        "pair": clean(pair_vec),
        "logits": clean(logits),
        "answer": answer
    }


def multi_source_interchange(model, base, sources):
    """Run base with each site replaced by its value from a clean source run."""

    valid_sites = {"subject", "relation", "pair"}

    if not set(sources).issubset(valid_sites):
        raise ValueError("Invalid site name")

    patches = {}

    for site, source in sources.items():
        source_result = run(model, *source)

        patches[site] = np.array(source_result[site], dtype=float)

    return run(model, *base, patch=patches)


def composed_prediction(table, base, sources):
    """Predict the answer based on independently composed subject and relation."""

    valid_sites = {"subject", "relation", "pair"}

    if not set(sources).issubset(valid_sites):
        raise ValueError("Invalid site name")

    if "pair" in sources:
        subject, relation = sources["pair"]
        return table[subject][relation]

    subject = sources["subject"][0] if "subject" in sources else base[0]
    relation = sources["relation"][1] if "relation" in sources else base[1]

    return table[subject][relation]


def hypothesis_agreement(model, table, cases):
    """Fraction of cases where the model agrees with the composed hypothesis."""

    if not cases:
        raise ValueError("Cases cannot be empty")

    agreements = 0

    for base, sources in cases:
        actual = multi_source_interchange(model, base, sources)["answer"]
        expected = composed_prediction(table, base, sources)

        if actual == expected:
            agreements += 1

    return round(agreements / len(cases), 4)