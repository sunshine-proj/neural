"""
Preparing time series for charts.

A test part can hold forty thousand values, more than a chart has pixels.
Thinning it by taking every n-th value would hide spikes, so each stretch
keeps its lowest and highest value and the worst prediction.
"""

DEFAULT_POINTS = 900
KEPT_PER_STRETCH = 3


def thin_predictions(predictions, points):
    """
    Reduce predictions to what a chart can show.

    Purpose: small answers without hiding extremes or large errors.

    Args:
        predictions: list of (position, previous, actual, predicted).
        points: about how many rows to keep.

    Returns:
        Rows of predictions, in order.
    """
    if len(predictions) <= points:
        return predictions

    stretches = max(1, points // KEPT_PER_STRETCH)
    kept = []
    for number in range(stretches):
        first = number * len(predictions) // stretches
        stop = (number + 1) * len(predictions) // stretches
        stretch = predictions[first:stop]
        chosen = {
            min(stretch, key=lambda row: row[2]),
            max(stretch, key=lambda row: row[2]),
            max(stretch, key=lambda row: -1.0 if row[3] is None
                else abs(row[3] - row[2])),
        }
        kept += sorted(chosen)
    return kept


def chart_series(predictions, forecast, first, last, points):
    """
    Build the data of a chart of predictions and forecast.

    Purpose: the answer to a request for one stretch of a run.

    Args:
        predictions: list of (position, previous, actual, predicted).
        forecast: list of (position, value).
        first: first position wanted, or None for all.
        last: last position wanted, or None for all.
        points: about how many predictions to keep.

    Returns:
        Dict with the whole range of positions, the number of predictions
        in the wanted stretch, and the rows to draw.
    """
    positions = [row[0] for row in (*predictions[:1], *predictions[-1:],
                                    *forecast[-1:])]
    low = positions[0] if positions else 0
    high = positions[-1] if positions else 0
    first = low if first is None else first
    last = high if last is None else last

    inside = [row for row in predictions if first <= row[0] <= last]
    return {
        "first": low, "last": high, "in_range": len(inside),
        "predictions": [
            {"position": position, "actual": actual, "predicted": predicted}
            for position, _, actual, predicted
            in thin_predictions(inside, points)],
        "forecast": [{"position": position, "value": value}
                     for position, value in forecast
                     if first <= position <= last],
    }
