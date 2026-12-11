import numpy as np


def cross_product(a, b):
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    return [
        a_arr[1] * b_arr[2] - a_arr[2] * b_arr[1],
        a_arr[2] * b_arr[0] - a_arr[0] * b_arr[2],
        a_arr[0] * b_arr[1] - a_arr[1] * b_arr[0],
    ]