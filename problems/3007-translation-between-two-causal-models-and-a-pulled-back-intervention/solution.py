from itertools import product


# ---- Provided code

def run_model(model, inputs, replace=None):
    setting = dict(inputs)

    for name in model["order"]:
        if name in model["mech"]:
            if replace and name in replace:
                setting[name] = replace[name](setting)
            else:
                setting[name] = model["mech"][name](setting)

    return setting


def input_names(model):
    return [
        name for name in model["order"]
        if name not in model["mech"]
    ]


# ---- Implementations

def is_bijection(tau, src_values, dst_values):
    src_names = list(src_values.keys())
    dst_names = set(dst_values.keys())

    source_settings = product(
        *(src_values[name] for name in src_names)
    )

    images = []

    for values in source_settings:
        setting = dict(zip(src_names, values))
        image = tau(setting)

        # Check destination keys
        if set(image.keys()) != dst_names:
            return False

        # Check destination allowed values
        for name, value in image.items():
            if value not in dst_values[name]:
                return False

        # Check injectivity
        if image in images:
            return False

        images.append(image)

    # Check surjectivity
    dst_names_list = list(dst_values.keys())

    destination_settings = product(
        *(dst_values[name] for name in dst_names_list)
    )

    for values in destination_settings:
        setting = dict(zip(dst_names_list, values))

        if setting not in images:
            return False

    return True


def commuting_count(src, dst, tau, src_replace=None, dst_replace=None):
    names = input_names(src)

    input_combinations = product(
        *(src["values"][name] for name in names)
    )

    count = 0
    total = 0

    for values in input_combinations:
        inputs = dict(zip(names, values))

        src_result = run_model(src, inputs, src_replace)
        dst_result = run_model(dst, inputs, dst_replace)

        translated = tau(src_result)

        total += 1

        if translated == dst_result:
            count += 1

    return count, total


def pull_back(src, dst, tau_inv, var, value):
    names = input_names(src)

    input_combinations = product(
        *(src["values"][name] for name in names)
    )

    # Store translated settings for every input combination
    settings_table = {}
    changed_variables = set()

    for values in input_combinations:
        inputs = dict(zip(names, values))

        # Run destination model with hard intervention
        dst_result = run_model(
            dst,
            inputs,
            replace={var: lambda s: value}
        )

        # Translate the result back to the source model
        src_setting = tau_inv(dst_result)

        key = tuple(inputs[name] for name in names)
        settings_table[key] = src_setting

        # Identify mechanisms that need replacement
        for name in src["order"]:
            if name in src["mech"]:
                original_value = src["mech"][name](src_setting)

                if original_value != src_setting[name]:
                    changed_variables.add(name)

    # Build replacement mechanisms
    replacements = {}

    for name in src["order"]:
        if name in changed_variables:

            def new_mechanism(setting, variable=name):
                key = tuple(setting[n] for n in names)
                return settings_table[key][variable]

            replacements[name] = new_mechanism

    return replacements