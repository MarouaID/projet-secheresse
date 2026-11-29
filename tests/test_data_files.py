
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

sources = {
    "GPCC Monthly": (
        "https://opendata.dwd.de/climate_environment/"
        "GPCC/GPCC_Precipitation_Analysis_Monthly/"
        "Version_2025/025_degree/"
    ),
    "CHIRPS v3": (
        "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/"
    )
}

headers = {"User-Agent": "Mozilla/5.0"}

for name, url in sources.items():

    print("\n" + "=" * 60)
    print("SOURCE :", name)
    print("=" * 60)

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=30
        )

        print("Code HTTP :", response.status_code)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        links = soup.find_all("a", href=True)

        print("Nombre de liens :", len(links))

        for link in links[:30]:
            label = link.get_text(" ", strip=True)
            href = urljoin(response.url, link["href"])

            print(f"- {label} -> {href}")

    except requests.exceptions.RequestException as error:
        print("Erreur :", error)
