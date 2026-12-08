def calculate_batch_health(
    predictions: list, confidence_threshold: float = 0.5
) -> dict:
  """
    Calculate health metrics for a batch prediction job.
    
    Args:
        predictions: list of prediction results, each a dict with 'status' and optionally 'confidence'
        confidence_threshold: threshold below which a prediction is considered low confidence
    
    Returns:
        dict with keys: 'success_rate', 'avg_confidence', 'low_confidence_rate'
        All values as percentages (0-100), rounded to 2 decimal places.
    """
  if not predictions:
    return {}

  total_count = len(predictions)
  success_count = 0
  confidence_sum = 0.0
  low_confidence_count = 0

  for item in predictions:
    if item.get("status") == "success":
      conf = float(item["confidence"])
      success_count += 1
      confidence_sum += conf
      if conf < confidence_threshold:
        low_confidence_count += 1

  success_rate = round((success_count / total_count) * 100, 2)

  if success_count == 0:
    return {
        "success_rate": success_rate,
        "avg_confidence": 0.0,
        "low_confidence_rate": 0.0,
    }

  avg_confidence = round((confidence_sum / success_count) * 100, 2)
  low_confidence_rate = round((low_confidence_count / success_count) * 100, 2)

  return {
      "success_rate": success_rate,
      "avg_confidence": avg_confidence,
      "low_confidence_rate": low_confidence_rate,
  }