import numpy as np

def square_relu(x: np.ndarray) -> dict:
    """
    Apply the Square ReLU activation function and compute its derivative.
    
    Args:
        x: Input numpy array of any shape
    
    Returns:
        Dictionary with 'output' and 'derivative' as numpy arrays
    """
    x = np.asarray(x, dtype=float)
    relu = np.maximum(0.0, x)
    
    output = np.round(relu ** 2, 4)
    derivative = np.round(2.0 * relu, 4)
    
    return {
        'output': output,
        'derivative': derivative
    }
