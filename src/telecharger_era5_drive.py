"""
Telecharge les donnees ERA5-Land de l'equipe depuis le dossier Google Drive
partage "Drought Data" (dossier RAW/ERA5).

Ces fichiers ont ete produits par le script d'extraction Earth Engine de la
branche "temperature" (scripts/era5/extract_era5.py) : un CSV par annee, avec
une ligne par jour et par pixel ERA5-Land (~9 km) de la plaine du Haouz.

Pourquoi ce script ?
--------------------
Pour que chaque membre puisse recuperer exactement les memes fichiers, sans
compte Earth Engine. Le dossier Drive doit etre partage "toute personne
disposant du lien". Les fichiers deja presents ne sont pas re-telecharges.

Utilisation (depuis la racine du projet)
----------------------------------------
    python -m src.telecharger_era5_drive

Sortie
------
    data/raw/era5/era5land_haouz_AAAA.csv          (journalier, par pixel)
    data/raw/era5/era5land_haouz_monthly_1981_2025.csv
"""
import html
import re
import time
import urllib.request
from pathlib import Path

# Dossier "Drought Data" partage par l'equipe.
ID_DOSSIER_RACINE = "1x8glHYiYaPjPOkAlxB9oidUBfCZjJgb-"
CHEMIN_DANS_DRIVE = ["RAW", "ERA5"]
MOTIF_FICHIERS = re.compile(r"^era5land_haouz_(\d{4}|monthly_\d{4}_\d{4})\.csv$")
DOSSIER_SORTIE = Path("data/raw/era5")

ENTETE_HTTP = {"User-Agent": "Mozilla/5.0"}


def _lire_url(url: str) -> bytes:
    requete = urllib.request.Request(url, headers=ENTETE_HTTP)
    with urllib.request.urlopen(requete, timeout=300) as reponse:
        return reponse.read()


def analyser_page_dossier(page: str) -> list:
    """Extrait les entrees de la page publique d'un dossier Drive.

    Returns
    -------
    list of dict
        {"nom": ..., "id": ..., "dossier": True/False}
    """
    entrees = []
    motif = r'<a href="(https://drive\.google\.com/[^"]+)"[^>]*>.*?<div class="flip-entry-title">(.*?)</div>'
    for lien, nom in re.findall(motif, page, re.S):
        dossier = re.search(r"/folders/([\w-]+)", lien)
        fichier = re.search(r"/file/d/([\w-]+)", lien) or re.search(r"[?&]id=([\w-]+)", lien)
        identifiant = (dossier or fichier).group(1) if (dossier or fichier) else None
        if identifiant:
            entrees.append({"nom": html.unescape(nom), "id": identifiant, "dossier": bool(dossier)})
    return entrees


def lister_dossier(id_dossier: str) -> list:
    """Liste le contenu d'un dossier Drive public."""
    page = _lire_url(f"https://drive.google.com/embeddedfolderview?id={id_dossier}")
    return analyser_page_dossier(page.decode("utf-8", "replace"))


def trouver_sous_dossier(id_racine: str, chemin: list) -> str:
    """Descend dans les sous-dossiers par leur nom (ex. ["RAW", "ERA5"])."""
    courant = id_racine
    for nom in chemin:
        enfants = [e for e in lister_dossier(courant) if e["dossier"] and e["nom"] == nom]
        if not enfants:
            raise FileNotFoundError(f"Sous-dossier '{nom}' introuvable dans le Drive")
        courant = enfants[0]["id"]
    return courant


def telecharger_fichier(id_fichier: str, destination: Path) -> bool:
    """Telecharge un fichier Drive public. Renvoie False s'il existait deja.

    On verifie que le contenu commence bien par l'en-tete CSV attendu : si le
    Drive renvoie une page HTML (fichier prive, quota...), on s'arrete.
    """
    if destination.exists():
        return False
    contenu = _lire_url(f"https://drive.google.com/uc?export=download&id={id_fichier}")
    debut = contenu[:200].decode("utf-8", "replace")
    if not (debut.startswith("DATE,") or debut.startswith("system:index") or debut.startswith("YEAR")):
        raise ValueError(f"{destination.name} : le Drive n'a pas renvoye un CSV ({debut[:60]!r})")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporaire = destination.with_suffix(".tmp")
    temporaire.write_bytes(contenu)
    temporaire.replace(destination)
    return True


def main() -> None:
    id_era5 = trouver_sous_dossier(ID_DOSSIER_RACINE, CHEMIN_DANS_DRIVE)
    fichiers = sorted(
        (e for e in lister_dossier(id_era5) if not e["dossier"] and MOTIF_FICHIERS.match(e["nom"])),
        key=lambda e: e["nom"],
    )
    print(f"{len(fichiers)} fichiers ERA5 trouves dans le Drive")
    for numero, fichier in enumerate(fichiers, start=1):
        nouveau = telecharger_fichier(fichier["id"], DOSSIER_SORTIE / fichier["nom"])
        print(f"[{numero}/{len(fichiers)}] {fichier['nom']} {'telecharge' if nouveau else 'deja present'}")
        if nouveau:
            time.sleep(1)


if __name__ == "__main__":
    main()
