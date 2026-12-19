"""Shared AQI rules, used by every script so the category is always the same.

Project-specific four-class grouping of daily PM2.5 (µg/m³):
    Good       <= 9.0
    Moderate   9.1 to 35.4
    Unhealthy  35.5 to 150.4
    Hazardous  > 150.4

This is a simplified project grouping, not the complete current US EPA AQI.
It combines several EPA health categories into the project's four labels.
"""

LABELS = ["Good", "Moderate", "Unhealthy", "Hazardous"]
UPPER_BOUNDS = [9.0, 35.4, 150.4]  # upper limit of Good, Moderate, Unhealthy

ADVICE = {
    "Good": "Air is clean. Normal outdoor activity is safe.",
    "Moderate": "Sensitive people should limit long outdoor activity.",
    "Unhealthy": "Wear an N95 mask and avoid prolonged outdoor activity. Keep children indoors.",
    "Hazardous": "Stay indoors. Keep windows closed and avoid all outdoor activity.",
}


def category(pm25):
    """Return the AQI class label for one PM2.5 value."""
    for upper, label in zip(UPPER_BOUNDS, LABELS):
        if pm25 <= upper:
            return label
    return LABELS[-1]
