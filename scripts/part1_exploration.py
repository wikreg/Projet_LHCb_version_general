# -*- coding: utf-8 -*-
"""
Partie 1 : Chargement et exploration des données (cellules 2 à 6).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uproot
from config import CHEMIN_DONNEES
from fonctions.donnees import charge_donnees, dessine_branche


def executer(chemin=CHEMIN_DONNEES, tracer_branches=True):

    # %% 2. Chargement des données
    fichier = uproot.open(chemin)
    arbre = fichier["DecayTree"]

    # %% 3. Exploration des données

    # On récupère l'arbre contenant les événements
    arbre = fichier["DecayTree"]

    # Nombre total de candidats
    print("Nombre de candidats :", arbre.num_entries)

    # Liste des branches
    print("\nBranches disponibles :")

    for branche in arbre.keys():
        print(branche)

    # %% 4. Chargement des données dans un DataFrame

    # Sélection des variables à étudier
    branches = arbre.keys()

    # Chargement des données expérimentales
    df = charge_donnees(chemin, branches)

    # Affichage des cinq premiers candidats
    print(df.head())
    print(df.shape)

    # %% 5 & 6. Histogrammes de toutes les branches

    # # Histogramme de la masse du D0
    # dessine_branche(df, "D0_MM", bins=500)

    # # Histogramme du temps de désintégration
    # dessine_branche(df, "D0_TAU", bins=500)

    # Tracé des histogrammes des 13 variables
    if tracer_branches:
        for branche in branches:
            dessine_branche(df, branche, bins=500)

    return df


if __name__ == "__main__":
    executer()
