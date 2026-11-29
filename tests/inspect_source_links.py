
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

sources = {
    "Maroc Meteo": "https://www.marocmeteo.ma/",
    "Open Data Morocco": "https://data.gov.ma/",
    "GPCC": "https://opendata.dwd.de/climate_environment/GPCC/",
    "CHIRPS": "https://www.chc.ucsb.edu/data/chirps"
}

# Extensions de fichiers susceptibles de contenir des données
extensions = (
    ".csv", ".xlsx", ".xls", ".nc", ".nc4",
    ".zip", ".grib", ".grb", ".json", ".tif", ".tiff"
)

# Mots-clés pouvant signaler une ressource intéressante
keywords = (
    "download", "data", "dataset", "api",
    "precip", "climate", "meteorolog", "file"
)

for name, url in sources.items():

    print("\n" + "=" * 60)
    print(f"SOURCE : {name}")
    print("=" * 60)

    try:
        response = requests.get(
            url,
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Extraire les liens présents dans la page
        links = []

        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            label = a.get_text(" ", strip=True)

            # Transformer les liens relatifs en liens absolus
            full_url = urljoin(response.url, href)

            # Éviter les doublons
            if full_url not in links:
                links.append(full_url)

        # Repérer les liens potentiellement intéressants
        relevant_links = []

        for link in links:
            link_lower = link.lower()

            if (
                link_lower.split("?")[0].endswith(extensions)
                or any(word in link_lower for word in keywords)
            ):
                relevant_links.append(link)

        print("Nombre total de liens :", len(links))
        print("Liens potentiellement intéressants :",
              len(relevant_links))

        for link in relevant_links[:20]:
            print("-", link)

        if not relevant_links:
            print("Aucun lien pertinent détecté dans le HTML.")

    except requests.exceptions.RequestException as error:
        print("Erreur :", error)
