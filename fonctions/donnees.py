# -*- coding: utf-8 -*-
"""
Fonctions de chargement et de visualisation des données.
(Issues des cellules 4, 5 et 20 du script initial)
"""

import uproot
import matplotlib.pyplot as plt


# %% Chargement des données dans un DataFrame

def charge_donnees(chemin_fichier, branches):

    # Ouverture du fichier et récupération du DecayTree
    with uproot.open(chemin_fichier) as fichier:
        arbre = fichier["DecayTree"]

        # Lecture des branches et conversion en DataFrame
        donnees = arbre.arrays(branches, library="pd")

    return donnees


# %% Visualisation et comparaison des distributions

def dessine_branche(df, branche, bins=100, df2=None):

    # Création d'une nouvelle figure
    plt.figure(figsize=(8, 5))

    # Histogramme d'un seul DataFrame
    if df2 is None:
        plt.hist(df[branche], bins=bins)
        plt.ylabel("Nombre de candidats")
        nom_fichier = "histogramme_" + branche + ".png"

    # Comparaison de deux DataFrames
    else:
        plt.hist(
            [df[branche], df2[branche]],
            bins=bins,
            histtype="step",
            density=True,
            label=["Région du pic", "Régions latérales"]
        )
        plt.ylabel("Densité normalisée")
        plt.legend()
        nom_fichier = "comparaison_" + branche + ".png"

    # Mise en forme du graphique
    plt.xlabel(branche)
    plt.title("Distribution de " + branche)
    plt.grid(alpha=0.3)

    # Sauvegarde de la figure dans le dossier figures/
    plt.savefig("figures/" + nom_fichier, dpi=300)

    # Affichage du graphique
    plt.show()