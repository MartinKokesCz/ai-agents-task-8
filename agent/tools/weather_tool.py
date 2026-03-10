"""Weather tool using the free Open-Meteo API (no API key required)."""
import requests


# WMO Weather Code descriptions
_WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def get_weather(location: str) -> str:
    """Get current weather for a location using Open-Meteo (free, no API key).

    The function first geocodes the location name to coordinates, then fetches
    the current weather from the Open-Meteo forecast API.

    Args:
        location: City or place name (e.g. 'Prague', 'New York', 'Tokyo').

    Returns:
        A formatted weather report string, or an error message.
    """
    try:
        # Step 1: Geocode the location name → lat/lon
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo_data = geo_resp.json()

        if not geo_data.get("results"):
            return f"Location '{location}' not found. Please try a different city name."

        place = geo_data["results"][0]
        lat = place["latitude"]
        lon = place["longitude"]
        city = place["name"]
        country = place.get("country", "")
        admin = place.get("admin1", "")
        full_name = ", ".join(filter(None, [city, admin, country]))

        # Step 2: Fetch current weather
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": [
                    "temperature_2m",
                    "apparent_temperature",
                    "relative_humidity_2m",
                    "wind_speed_10m",
                    "wind_direction_10m",
                    "weather_code",
                    "precipitation",
                    "surface_pressure",
                ],
                "timezone": "auto",
                "wind_speed_unit": "kmh",
            },
            timeout=10,
        )
        weather_resp.raise_for_status()
        weather_data = weather_resp.json()

        cur = weather_data.get("current", {})
        code = cur.get("weather_code", 0)
        condition = _WMO_CODES.get(code, f"Unknown (code {code})")

        temp = cur.get("temperature_2m", "N/A")
        feels_like = cur.get("apparent_temperature", "N/A")
        humidity = cur.get("relative_humidity_2m", "N/A")
        wind_speed = cur.get("wind_speed_10m", "N/A")
        wind_dir = cur.get("wind_direction_10m", "N/A")
        precipitation = cur.get("precipitation", 0)
        pressure = cur.get("surface_pressure", "N/A")
        timezone = weather_data.get("timezone", "UTC")

        return (
            f"Current weather in {full_name}:\n"
            f"  Condition:     {condition}\n"
            f"  Temperature:   {temp}°C (feels like {feels_like}°C)\n"
            f"  Humidity:      {humidity}%\n"
            f"  Wind:          {wind_speed} km/h from {wind_dir}°\n"
            f"  Precipitation: {precipitation} mm\n"
            f"  Pressure:      {pressure} hPa\n"
            f"  Timezone:      {timezone}\n"
            f"  Coordinates:   {lat:.4f}°N, {lon:.4f}°E"
        )

    except requests.RequestException as e:
        return f"Network error while fetching weather for '{location}': {e}"
    except Exception as e:
        return f"Error getting weather for '{location}': {e}"
