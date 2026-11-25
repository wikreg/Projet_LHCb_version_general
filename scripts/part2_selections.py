# -*- coding: utf-8 -*-
"""
Partie 2 : Premières sélections, identification pion/kaon et estimation S/B
(cellules 7 à 21).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from fonctions.donnees import dessine_branche
from fonctions.selection import estime_signal_fond
from scripts import part1_exploration


def executer(df=None):

    if df is None:
        df = part1_exploration.executer(tracer_branches=False)

    # %% 7. Première sélection des candidats D0

    # Sélection des candidats dont la direction est bien alignée
    df_selection = df[df["D0_DIRA_OWNPV"] > 0.99]

    # Comparaison du nombre de candidats
    print("Nombre initial :", len(df))
    print("Nombre après sélection :", len(df_selection))

    # Histogramme des masses après sélection
    dessine_branche(df_selection, "D0_MM", bins=500)

    # %% 8. Comparaison avant et après sélection

    # Définition des mêmes classes pour les deux histogrammes
    bornes = np.histogram_bin_edges(df["D0_MM"], bins=500)

    # Création d'une figure
    plt.figure(figsize=(8, 5))

    # Histogramme avant sélection
    plt.hist(df["D0_MM"], bins=bornes, histtype="step",
             label="Avant sélection")

    # Histogramme après sélection
    plt.hist(df_selection["D0_MM"], bins=bornes, histtype="step",
             label="Après sélection")

    # Mise en forme du graphique
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats")
    plt.title("Effet de la sélection sur la masse du D0")
    plt.legend()
    plt.grid(alpha=0.3)

    # Sauvegarde du graphique
    plt.savefig("figures/comparaison_selection.png", dpi=300)

    plt.show()

    # %% 9. Sélection à partir de l'identification du pion

    # Conservation des candidats compatibles avec un pion
    df_selection_pion = df[df["piminus_ProbNNpi"] > 0.5].copy()

    # Comparaison du nombre de candidats
    print("Nombre initial :", len(df))
    print("Après sélection du pion :", len(df_selection_pion))

    # %% 10. Comparaison avant et après sélection du pion
    # Comparaison des masses avant et après sélection du pion
    plt.figure(figsize=(8, 5))

    # Distribution avant sélection
    plt.hist(df["D0_MM"], bins=bornes, histtype="step",
             label="Avant sélection")

    # Distribution après sélection du pion
    plt.hist(df_selection_pion["D0_MM"], bins=bornes,
             histtype="step", label="Après sélection du pion")

    # Mise en forme
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats")
    plt.title("Effet de la sélection du pion sur la masse")
    plt.legend()
    plt.grid(alpha=0.3)

    # Sauvegarde de la comparaison
    plt.savefig("figures/comparaison_selection_pion.png", dpi=300)
    # Affichage
    plt.show()

    # %% 11. Sélection à partir de l'identification du kaon

    # Conservation des candidats compatibles avec un kaon
    df_selection_kaon = df[df["Kplus_ProbNNk"] > 0.5]

    # Comparaison du nombre de candidats
    print("Nombre initial :", len(df))
    print("Après sélection du kaon :", len(df_selection_kaon))

    # %% 12. Comparaison avant et après sélection du kaon

    # Création de la figure
    plt.figure(figsize=(8, 5))

    # Histogramme des masses avant sélection
    plt.hist(df["D0_MM"], bins=bornes, histtype="step",
             label="Avant sélection")

    # Histogramme des masses après sélection du kaon
    plt.hist(df_selection_kaon["D0_MM"], bins=bornes,
             histtype="step", label="Après sélection du kaon")

    # Mise en forme du graphique
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats")
    plt.title("Effet de la sélection du kaon sur la masse")
    plt.legend()
    plt.grid(alpha=0.3)

    # Sauvegarde de la figure
    plt.savefig("figures/comparaison_selection_kaon.png", dpi=300)

    # Affichage du graphique
    plt.show()

    # %% 13. Combinaison des sélections du pion et du kaon

    # Conditions d'identification des deux particules
    selection_pion = df["piminus_ProbNNpi"] > 0.5
    selection_kaon = df["Kplus_ProbNNk"] > 0.5

    # Conservation des candidats respectant les deux conditions
    df_selection_comb = df[selection_pion & selection_kaon]

    # Comparaison du nombre de candidats
    print("Nombre initial :", len(df))
    print("Après sélection du pion :", len(df_selection_pion))
    print("Après sélection du kaon :", len(df_selection_kaon))
    print("Après combinaison :", len(df_selection_comb))

    # %% 14. Comparaison des sélections du pion et du kaon

    # Création de la figure
    plt.figure(figsize=(8, 5))

    # Distribution initiale
    plt.hist(df["D0_MM"], bins=bornes, histtype="step",
             label="Avant sélection")

    # Distribution après sélection du kaon
    plt.hist(df_selection_kaon["D0_MM"], bins=bornes,
             histtype="step", label="Sélection du kaon")

    # Distribution après sélection du pion et du kaon
    plt.hist(df_selection_comb["D0_MM"], bins=bornes,
             histtype="step", color="red", label="Sélection pion + kaon")

    # Mise en forme du graphique
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats")
    plt.title("Comparaison des différentes sélections")
    plt.legend()
    plt.grid(alpha=0.3)

    # Sauvegarde de la figure
    plt.savefig("figures/comparaison_selection_combinee.png", dpi=300)

    # Affichage de la figure
    plt.show()

    # %% 15. Estimation du signal et du bruit de fond

    # On récupère les masses après sélection du pion et du kaon
    masses = df_selection_comb["D0_MM"]

    # Comptage des candidats dans la région du pic
    N_pic = ((masses >= 1855) & (masses < 1875)).sum()

    # Comptage des candidats à gauche du pic
    N_gauche = ((masses >= 1820) & (masses < 1840)).sum()

    # Comptage des candidats à droite du pic
    N_droite = ((masses >= 1890) & (masses < 1910)).sum()

    # Affichage des résultats
    print("Candidats dans le pic :", N_pic)
    print("Candidats à gauche :", N_gauche)
    print("Candidats à droite :", N_droite)

    # Estimation du bruit de fond sous le pic
    B = (N_gauche + N_droite) / 2

    # Estimation du nombre de candidats du signal
    S = N_pic - B

    # Affichage des résultats
    print("Bruit de fond estimé :", B)
    print("Signal estimé :", S)

    # %% 16. Estimation avant toute sélection

    S_initial, B_initial = estime_signal_fond(df)

    print("Signal initial :", S_initial)
    print("Fond initial :", B_initial)
    print("Rapport S/B initial :", S_initial / B_initial)

    # %% 17. Évaluation de la sélection combinée

    # Estimation après sélection du pion et du kaon
    S_final, B_final = estime_signal_fond(df_selection_comb)

    # Pourcentage de signal et de bruit de fond conservé
    signal_conserve = 100 * S_final / S_initial
    fond_conserve = 100 * B_final / B_initial

    # Calcul des rapports signal/bruit
    rapport_initial = S_initial / B_initial
    rapport_final = S_final / B_final

    # Affichage des résultats
    print("Signal conservé (%) :", signal_conserve)
    print("Bruit de fond conservé (%) :", fond_conserve)
    print("Rapport S/B initial :", rapport_initial)
    print("Rapport S/B final :", rapport_final)

    # %% 18. Évaluation de la sélection du kaon

    # Estimation du signal et du bruit de fond
    S_kaon, B_kaon = estime_signal_fond(df_selection_kaon)

    # Calcul du rapport signal/bruit
    rapport_kaon = S_kaon / B_kaon

    # Affichage des résultats
    print("Signal après sélection du kaon :", S_kaon)
    print("Fond après sélection du kaon :", B_kaon)

    # %% 19. Séparation des échantillons signal et bruit de fond

    # Masse des candidats après sélection du pion et du kaon
    masses = df_selection_comb["D0_MM"]

    # Région centrale : échantillon enrichi en signal
    df_pic = df_selection_comb[
        (masses >= 1855) & (masses < 1875)
    ].copy()

    # Régions latérales : échantillon enrichi en bruit de fond
    df_fond = df_selection_comb[
        ((masses >= 1820) & (masses < 1840)) |
        ((masses >= 1890) & (masses < 1910))
    ].copy()

    # Vérification des effectifs
    print("Candidats dans le pic :", len(df_pic))
    print("Candidats dans les régions latérales :", len(df_fond))

    # %% 20. Comparaison des distributions du signal et du bruit de fond

    # Comparaison des distributions de D0_MINIP
    dessine_branche(df_pic, "D0_MINIP", bins=100, df2=df_fond)

    # %% 21. Amélioration de la sélection avec D0_DIRA_OWNPV

    # Seuil de sélection à tester
    seuil_dira = 0.999

    # Application de la sélection après identification du pion et du kaon
    df_selection_dira = df_selection_comb[df_selection_comb["D0_DIRA_OWNPV"] > seuil_dira].copy()

    # Estimation du signal et du bruit de fond avant sélection
    S_avant, B_avant = estime_signal_fond(df_selection_comb)

    # Estimation après la sélection sur D0_DIRA_OWNPV
    S_apres, B_apres = estime_signal_fond(df_selection_dira)

    # Comparaison des résultats
    print("Nombre de candidats avant :", len(df_selection_comb))
    print("Nombre de candidats après :", len(df_selection_dira))

    print("Signal avant :", S_avant)
    print("Signal après :", S_apres)

    print("Bruit de fond avant :", B_avant)
    print("Bruit de fond après :", B_apres)

    print("Rapport S/B avant :", S_avant / B_avant)
    print("Rapport S/B après :", S_apres / B_apres)

    # Pourcentage de signal et de bruit de fond conservé
    print("Signal conservé (%) :", 100 * S_apres / S_avant)
    print("Fond conservé (%) :", 100 * B_apres / B_avant)

    return df_selection_comb, df_selection_dira


if __name__ == "__main__":
    executer()