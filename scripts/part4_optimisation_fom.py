# -*- coding: utf-8 -*-
"""
Partie 4 : Optimisation des sélections par FOM avec et sans PID
(cellules 35 à 41).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from fonctions.selection import FOM_variable
from scripts import part1_exploration, part2_selections


def executer(df=None, df_selection_comb=None, df_selection_dira=None):

    if df is None:
        df = part1_exploration.executer(tracer_branches=False)
    if df_selection_comb is None or df_selection_dira is None:
        df_selection_comb, df_selection_dira = part2_selections.executer(df=df)

    # %% 35. Optimisation de la sélection avec la FOM (D0_DIRA_OWNPV)

    seuils = np.array([0.99, 0.995, 0.998, 0.999, 0.9995])

    FOM, seuil_optimal = FOM_variable(
        df_selection_comb, "D0_DIRA_OWNPV", seuils
    )

    print("Meilleur seuil testé :", seuil_optimal)

    # %% 36. Affinement du seuil de sélection DIRA

    # Test de seuils autour de 0.999
    seuils = np.array([0.9985, 0.9987, 0.9989, 0.999,
                       0.9991, 0.9993, 0.9995])

    # Calcul et représentation de la FOM
    FOM, seuil_optimal = FOM_variable(
        df_selection_comb, "D0_DIRA_OWNPV", seuils
    )

    print("Meilleur seuil testé :", seuil_optimal)

    # %% 37. Optimisation sur D0_MINIPCHI2

    seuils = np.array([2, 5, 10, 20, 50, 100])

    FOM, seuil_optimal = FOM_variable(
        df_selection_dira, "D0_MINIPCHI2", seuils, sens="<"
    )

    print("Meilleur seuil testé :", seuil_optimal)

    # %% 38. Optimisation sans sélection initiale du pion et du kaon

    # Seuils à tester pour D0_DIRA_OWNPV
    seuils = np.array([0.99, 0.995, 0.998, 0.999, 0.9995])

    # Optimisation à partir de toutes les données
    FOM_sans_PID, seuil_dira_sans_PID = FOM_variable(
        df, "D0_DIRA_OWNPV", seuils
    )

    print("Meilleur seuil sans identification :", seuil_dira_sans_PID)

    # %% 39. Affinement de DIRA sans identification

    # Test de seuils plus élevés
    seuils = np.array([0.9995, 0.9996, 0.9997,
                       0.9998, 0.9999])

    # Calcul de la FOM
    FOM_sans_PID, seuil_dira_sans_PID = FOM_variable(
        df, "D0_DIRA_OWNPV", seuils
    )

    print("Meilleur seuil testé :", seuil_dira_sans_PID)

    # %% 40. Optimisation de DIRA sans identification près de 1

    # Nouveaux seuils
    seuils = np.array([0.99990, 0.99992, 0.99994,
                       0.99996, 0.99998, 0.99999])

    # Nombre de candidats conservés
    for seuil in seuils:
        N = (df["D0_DIRA_OWNPV"] > seuil).sum()
        print("Seuil :", seuil, "Candidats :", N)

    # Calcul de la FOM
    FOM_sans_PID, seuil_dira_sans_PID = FOM_variable(
        df, "D0_DIRA_OWNPV", seuils
    )

    print("Meilleur seuil testé :", seuil_dira_sans_PID)

    # %% 41. Optimisation de MINIPCHI2 sans identification

    # Sélection DIRA sans identification du pion et du kaon
    df_sans_PID_dira = df[df["D0_DIRA_OWNPV"] > 0.9999].copy()

    # Seuils à tester pour D0_MINIPCHI2
    seuils = np.array([2, 5, 10, 20, 50, 100])

    # Calcul de la FOM
    FOM_sans_PID, seuil_minip_sans_PID = FOM_variable(
        df_sans_PID_dira, "D0_MINIPCHI2", seuils, sens="<"
    )

    print("Meilleur seuil testé :", seuil_minip_sans_PID)

    return df_selection_dira


if __name__ == "__main__":
    executer()