
import requests

# Sources à tester
sources = {
    "Maroc Meteo": "https://www.marocmeteo.ma/",
    "Open Data Morocco": "https://data.gov.ma/",
    "GPCC": "https://opendata.dwd.de/climate_environment/GPCC/",
    "CHIRPS": "https://www.chc.ucsb.edu/data/chirps"
}

# Tester la connexion à chaque source
for name, url in sources.items():

    print(f"\n{'=' * 50}")
    print(f"Source : {name}")
    print(f"URL : {url}")

    try:
        response = requests.get(
            url,
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        print("Code HTTP :", response.status_code)
        print("URL finale :", response.url)
        print("Type de contenu :", response.headers.get("Content-Type"))
        print("Taille reçue :", len(response.content), "octets")

    except requests.exceptions.RequestException as error:
        print("Erreur :", error)
