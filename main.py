# -*- coding: utf-8 -*-
"""
Script principal : enchaîne toutes les parties de l'analyse LHCb (D0 -> K- pi+).
Il est aussi possible d'exécuter chaque fichier de scripts/ individuellement.
"""

from config import CHEMIN_DONNEES
from scripts import (
    part1_exploration,
    part2_selections,
    part3_fit_masse,
    part4_optimisation_fom,
    part5_duree_de_vie,
    part6_splot,
    part7_etudes_avancees,
)


if __name__ == "__main__":
    # Partie 1 : Chargement et exploration des données
    df = part1_exploration.executer(chemin=CHEMIN_DONNEES, tracer_branches=True)

    # Partie 2 : Premières sélections, identification pion/kaon et estimation S/B
    df_selection_comb, df_selection_dira = part2_selections.executer(df=df)

    # Partie 3 : Fits de masse (fond uniforme et fond linéaire)
    (df_selection_dira, N_obs, centres, erreurs,
     bornes_fit, largeur_classe, chi2_reduit_lin) = part3_fit_masse.executer(
        df_selection_dira=df_selection_dira
    )

    # Partie 4 : Optimisation des sélections avec la FOM (avec et sans PID)
    part4_optimisation_fom.executer(
        df=df,
        df_selection_comb=df_selection_comb,
        df_selection_dira=df_selection_dira
    )

    # Partie 5 : Mesure de la durée de vie (exponentielle simple et avec fond)
    df_selection_finale = part5_duree_de_vie.executer(
        df_selection_dira=df_selection_dira
    )

    # Partie 6 : Méthode sPlot et fit pondéré de la durée de vie
    resultats_splot = part6_splot.executer(
        df_selection_finale=df_selection_finale
    )

    # # Partie 7 (3.7) : Parabole négative, sWeights manuels et bandes latérales
    # part7_etudes_avancees.executer(
    #     df_selection_dira=df_selection_dira,
    #     N_obs=N_obs,
    #     centres=centres,
    #     erreurs=erreurs,
    #     bornes_fit=bornes_fit,
    #     largeur_classe=largeur_classe,
    #     chi2_reduit_lin=chi2_reduit_lin,
    #     resultats_splot=resultats_splot
    # )
