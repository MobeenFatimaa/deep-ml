import numpy as np

def sobel_edge_detection(image):
    """
    Apply Sobel edge detection to a grayscale image.
    """
    try:
        image = np.array(image, dtype=float)

        # Validate input dimensions
        if image.ndim != 2 or image.shape[0] < 3 or image.shape[1] < 3:
            return -1

        # Validate pixel values
        if not np.all(np.isfinite(image)) or np.any(image < 0) or np.any(image > 255):
            return -1

        # Standard Sobel kernels
        Gx = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ])

        Gy = np.array([
            [-1, -2, -1],
            [ 0,  0,  0],
            [ 1,  2,  1]
        ])

        h, w = image.shape
        magnitude = np.zeros((h - 2, w - 2))

        # Apply valid convolution
        for i in range(h - 2):
            for j in range(w - 2):
                region = image[i:i+3, j:j+3]

                gx = np.sum(region * Gx)
                gy = np.sum(region * Gy)

                magnitude[i, j] = np.sqrt(gx**2 + gy**2)

        # Normalize magnitude to [0, 255]
        max_val = np.max(magnitude)

        if max_val > 0:
            magnitude = magnitude * (255 / max_val)

        return np.rint(magnitude).astype(int).tolist()

    except (ValueError, TypeError):
        return -1