def calculate_parameters(layers: list[dict]) -> int:
    """
    Calculate the total number of trainable parameters in a neural network.

    Args:
        layers: List of dictionaries, each describing a layer.

    Returns:
        Total number of trainable parameters (int).
    """
    total_params = 0

    for layer in layers:
        layer_type = layer['type']
        has_bias = layer.get('bias', True)

        if layer_type == 'dense':
            weights = layer['input_size'] * layer['output_size']
            biases = layer['output_size'] if has_bias else 0
            total_params += weights + biases

        elif layer_type == 'conv2d':
            k = layer['kernel_size']
            weights = layer['in_channels'] * layer['out_channels'] * k * k
            biases = layer['out_channels'] if has_bias else 0
            total_params += weights + biases

        else:
            raise ValueError(f"Unsupported layer type: {layer_type}")

    return total_params
