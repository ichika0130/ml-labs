"""Retraining trigger policy.

A daily job runs the drift check on that day's requests and, when labelled feedback is
available, measures accuracy on it. Retraining is triggered when
  (a) the drift check raised an alert on 3 consecutive days, or
  (b) accuracy on labelled data is more than 5 points (absolute) below the reference
      accuracy of the deployed model (0.9231 -> trigger below 0.8731).
A trigger opens a retraining job; the new model must pass the same CI tests (including the
regression test) and beat the deployed model on the fixed regression set before it replaces it.
"""
CONSECUTIVE_DAYS = 3
MAX_ACC_DROP = 0.05


def should_retrain(daily_alerts, accuracy=None, reference_accuracy=0.9231):
    """daily_alerts: list of booleans, oldest first (one per day). Returns (bool, reason)."""
    run = 0
    for a in daily_alerts:
        run = run + 1 if a else 0
    if run >= CONSECUTIVE_DAYS:
        return True, f"drift alert on {run} consecutive days"
    if accuracy is not None and reference_accuracy - accuracy > MAX_ACC_DROP:
        return True, f"accuracy {accuracy:.4f} is {reference_accuracy - accuracy:.4f} below {reference_accuracy:.4f}"
    return False, "no trigger"
