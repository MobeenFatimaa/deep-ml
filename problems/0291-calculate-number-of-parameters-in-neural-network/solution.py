def count_parameters(layers: list) -> int:
    """
    Count the total number of trainable parameters in a neural network.

    Args:
        layers: A list of dictionaries describing each layer.
                Each dict contains 'type' and layer-specific parameters.

    Returns:
        Total number of trainable parameters as an integer.
    """
    total_params = 0

    for layer in layers:
        layer_type = layer["type"].lower()

        if layer_type == "dense":
            in_features = layer["input_size"]
            out_features = layer["output_size"]
            use_bias = layer.get("use_bias", True)

            params = in_features * out_features
            if use_bias:
                params += out_features
            total_params += params

        elif layer_type == "conv2d":
            in_channels = layer["in_channels"]
            out_channels = layer["out_channels"]
            kernel_size = layer["kernel_size"]
            use_bias = layer.get("use_bias", True)

            if isinstance(kernel_size, (tuple, list)):
                k_h, k_w = kernel_size[0], kernel_size[1]
            else:
                k_h = k_w = kernel_size

            params = k_h * k_w * in_channels * out_channels
            if use_bias:
                params += out_channels
            total_params += params

        elif layer_type == "embedding":
            num_embeddings = layer["num_embeddings"]
            embedding_dim = layer["embedding_dim"]
            total_params += num_embeddings * embedding_dim

        else:
            raise ValueError(f"Unsupported layer type: {layer['type']!r}")

    return int(total_params)