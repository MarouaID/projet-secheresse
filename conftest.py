# Ce fichier a la racine du projet place la racine dans sys.path pour pytest :
# les tests peuvent ainsi ecrire "from src.mon_module import ...".

# L'archive NASA POWER n'est plus maintenue : pytest ne la parcourt pas.
collect_ignore = ["archive"]
