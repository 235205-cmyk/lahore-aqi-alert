"""Shared PM2.5 category rules and health advice.

Uses current 2024 US EPA PM2.5 concentration breakpoints as a reference.
These are project-level daily PM2.5 categories, not a complete official
AQI calculation: the project uses CAMS modelled data and daily averages,
and does not calculate every pollutant sub-index.
"""
LABELS = [
    "Good", "Moderate", "Unhealthy for Sensitive Groups",
    "Unhealthy", "Very Unhealthy", "Hazardous",
]
UPPER_BOUNDS = [9.0, 35.4, 55.4, 125.4, 225.4]
ADVICE = {
    "Good": "Air quality is good. Enjoy your usual outdoor activities.",
    "Moderate": "Air quality is acceptable. Unusually sensitive people may consider reducing prolonged outdoor exertion.",
    "Unhealthy for Sensitive Groups": "Children, older adults, and people with heart or lung conditions should reduce prolonged outdoor exertion.",
    "Unhealthy": "Everyone may begin to experience health effects. Sensitive groups should avoid prolonged outdoor exertion.",
    "Very Unhealthy": "Health alert: everyone may experience more serious health effects. Reduce outdoor activity.",
    "Hazardous": "Health emergency conditions: everyone should avoid outdoor exertion and follow local health guidance.",
}
def category(pm25):
    """Return the project PM2.5 category using current EPA concentration bands.

    EPA concentration inputs are truncated (not rounded) to one decimal place.
    """
    import math
    value = math.floor(max(0.0, float(pm25)) * 10) / 10
    for upper, label in zip(UPPER_BOUNDS, LABELS):
        if value <= upper:
            return label
    return LABELS[-1]
