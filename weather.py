import logging

import requests

import config

logger = logging.getLogger("icata-bot.weather")


class Weather:
    def __init__(self):
        self.key = config.WEATHER_API_KEY

    def get(self, city):
        if not self.key:
            return {"error": "No tengo configurada la API de clima"}
        if not city:
            return {"error": "No especificaste una ciudad"}

        try:
            res = requests.get(
                "http://api.weatherapi.com/v1/current.json",
                params={"key": self.key, "q": city},
                timeout=5,
            )
        except requests.exceptions.Timeout:
            logger.error("Timeout consultando WeatherAPI para %s", city)
            return {"error": "El servicio de clima tardó demasiado en responder"}
        except requests.exceptions.RequestException:
            logger.exception("Error de red consultando WeatherAPI")
            return {"error": "No se pudo conectar al servicio de clima"}

        if res.status_code != 200:
            logger.error("WeatherAPI devolvió %s: %s", res.status_code, res.text)
            return {"error": "No se pudo obtener el clima de esa ubicación"}

        try:
            data = res.json()
            return {
                "temperatura": f"{data['current']['temp_c']} grados",
                "condicion": data["current"]["condition"]["text"],
            }
        except (KeyError, ValueError):
            logger.exception("Respuesta inesperada de WeatherAPI")
            return {"error": "Respuesta de clima inválida"}
