import numpy as np


def joint_streams(text, own, other, tau, pad):
    """Return the (T, 2Q + 1) array of text, own audio and other audio streams."""
    text = np.asarray(text)
    own = np.asarray(own)
    other = np.asarray(other)

    T, Q = own.shape

    result = np.full((T, 2 * Q + 1), pad, dtype=np.result_type(text, own, other, pad))

    # Text tokens remain unchanged
    result[:, 0] = text

    # Semantic tokens remain in their original rows
    result[:, 1] = own[:, 0]
    result[:, Q + 1] = other[:, 0]

    # Shift acoustic tokens by tau rows
    if tau < T:
        result[tau:, 2:Q + 1] = own[:T - tau, 1:]
        result[tau:, Q + 2:] = other[:T - tau, 1:]

    return result


def next_input(sampled, other_row):
    """Return the sampled row with the other speaker's tokens replaced by the real ones."""
    result = list(sampled)
    Q = len(other_row)

    result[-Q:] = other_row

    return result


def decodable_frames(joint, Q, tau):
    """Return the model's own complete audio frames with the delay removed."""
    T = len(joint)

    frames = []

    for t in range(T - tau):
        frame = [joint[t, 1]]

        for q in range(1, Q):
            frame.append(joint[t + tau, 1 + q])

        frames.append(frame)

    return frames