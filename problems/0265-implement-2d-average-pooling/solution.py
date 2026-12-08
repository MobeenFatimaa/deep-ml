def avg_pool_2d(
    input_matrix: list[list[float]], pool_size: int
) -> list[list[float]]:
  """
    Perform 2D average pooling on the input matrix.
    
    Args:
        input_matrix: 2D input array of shape (H, W)
        pool_size: Size of the square pooling window
        
    Returns:
        2D array after average pooling of shape (H//pool_size, W//pool_size)
    """
  if not input_matrix or not input_matrix[0] or pool_size <= 0:
    return []

  height = len(input_matrix)
  width = len(input_matrix[0])
  out_height = height // pool_size
  out_width = width // pool_size
  area = float(pool_size * pool_size)

  output: list[list[float]] = []
  for r in range(out_height):
    row_start = r * pool_size
    row_end = row_start + pool_size
    out_row: list[float] = []
    for c in range(out_width):
      col_start = c * pool_size
      col_end = col_start + pool_size
      window_sum = sum(
          input_matrix[i][j]
          for i in range(row_start, row_end)
          for j in range(col_start, col_end)
      )
      out_row.append(window_sum / area)
    output.append(out_row)

  return output