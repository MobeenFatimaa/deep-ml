def calculate_sla_metrics(requests: list, latency_sla_ms: float = 100.0) -> dict:
  """
    Calculate SLA compliance metrics for a model serving endpoint.
    
    Args:
        requests: list of request results, each a dict with 'latency_ms' and 'status'
        latency_sla_ms: maximum acceptable latency in ms for SLA compliance
    
    Returns:
        dict with keys: 'latency_sla_compliance', 'error_rate', 'overall_sla_compliance'
        All values as percentages (0-100), rounded to 2 decimal places.
    """
  if not requests:
    return {}

  total_count = len(requests)
  success_count = 0
  compliant_count = 0
  failure_count = 0

  for req in requests:
    status = req.get("status")
    latency = req.get("latency_ms", float("inf"))

    if status == "success":
      success_count += 1
      if latency <= latency_sla_ms:
        compliant_count += 1
    elif status in ("error", "timeout"):
      failure_count += 1

  latency_sla_compliance = (
      round((compliant_count / success_count) * 100, 2)
      if success_count > 0
      else 0.0
  )
  error_rate = round((failure_count / total_count) * 100, 2)
  overall_sla_compliance = round((compliant_count / total_count) * 100, 2)

  return {
      "latency_sla_compliance": latency_sla_compliance,
      "error_rate": error_rate,
      "overall_sla_compliance": overall_sla_compliance,
  }