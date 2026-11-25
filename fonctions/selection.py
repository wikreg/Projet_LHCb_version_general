# -*- coding: utf-8 -*-
"""
Fonctions d'estimation signal/bruit de fond et d'optimisation par FOM.
(Issues des cellules 16, 35 et 37 du script initial)
"""

import numpy as np
import matplotlib.pyplot as plt
from fonctions.fit_masse import fit_masse


# %% Fonction d'estimation du signal et du bruit de fond

def estime_signal_fond(df):

    # Récupération des masses
    masses = df["D0_MM"]

    # Comptage dans les trois régions
    N_pic = ((masses >= 1855) & (masses < 1875)).sum()
    N_gauche = ((masses >= 1820) & (masses < 1840)).sum()
    N_droite = ((masses >= 1890) & (masses < 1910)).sum()

    # Estimation du bruit de fond
    B = (N_gauche + N_droite) / 2

    # Estimation du signal
    S = N_pic - B

    return S, B


# %% Optimisation de la sélection avec la FOM

def FOM_variable(df, variable, seuils, sens=">"):

    # Liste pour conserver les valeurs de la FOM
    FOM = []

    # Test des différents seuils
    for seuil in seuils:

        # Sélection des candidats
        if sens == ">":
            df_test = df[df[variable] > seuil].copy()
        else:
            df_test = df[df[variable] < seuil].copy()

        # Calcul du signal et du bruit de fond
        S, B = fit_masse(df_test)

        # Calcul de la FOM
        fom = S / np.sqrt(S + B)
        FOM.append(fom)

        print("Seuil :", seuil, "FOM :", fom)

    # Recherche du meilleur seuil
    indice_max = np.argmax(FOM)
    seuil_optimal = seuils[indice_max]

    # Représentation graphique
    plt.figure(figsize=(8, 5))
    plt.plot(seuils, FOM, "o-")
    plt.xlabel("Seuil de " + variable)
    plt.ylabel("FOM")
    plt.title("Optimisation de " + variable)
    plt.grid(alpha=0.3)

    # Sauvegarde dans le dossier figures/
    plt.savefig("figures/FOM_" + variable + ".png", dpi=300)

    plt.show()

    return FOM, seuil_optimal