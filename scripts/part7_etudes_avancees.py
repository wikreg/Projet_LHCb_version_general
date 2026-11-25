# -*- coding: utf-8 -*-
"""
Partie 7 (Section 3.7) : Études avancées
- Ajustement de masse avec bruit de fond parabolique négatif
- Vérification des sWeights par calcul manuel matriciel
- Extraction du signal en temps de vol par soustraction des bandes latérales
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import zfit
from fonctions.etudes_avancees import (
    fit_masse_parabole_bkg,
    calcul_sweights_manuel
)
from scripts import part3_fit_masse, part6_splot

from config import (
    COULEUR_DONNEES, COULEUR_FIT, COULEUR_SIGNAL,
    COULEUR_FOND, COULEUR_SECONDAIRE
)


def executer(df_selection_dira=None, N_obs=None, centres=None, erreurs=None,
             bornes_fit=None, largeur_classe=None, chi2_reduit_lin=None,
             resultats_splot=None):

    # Récupération des résultats des parties précédentes si lancé seul
    if df_selection_dira is None or N_obs is None:
        (df_selection_dira, N_obs, centres, erreurs,
         bornes_fit, largeur_classe, chi2_reduit_lin) = part3_fit_masse.executer()

    if resultats_splot is None:
        df_selection_finale = df_selection_dira[
            df_selection_dira["D0_MINIPCHI2"] < 50
        ].copy()
        resultats_splot = part6_splot.executer(
            df_selection_finale=df_selection_finale
        )

    (df_splot, result_masse_splot, sig_model_splot, bkg_model_splot,
     mu_splot, sigma_splot, n_sig_splot, n_bkg_splot, poids_signal,
     bornes_t, centres_t, N_sig_t, erreur_sig_t) = resultats_splot

    # %% 60. Ajustement de la masse avec un bruit de fond parabolique négatif

    m_min = 1820
    m_max = 1910

    (res_pb, mod_pb, sig_pb, bkg_pb, masses_pb,
     mu_pb, sigma_pb, c1_pb, c2_pb, n_sig_pb, n_bkg_pb) = fit_masse_parabole_bkg(
        df_selection_dira, branche="D0_MM", m_min=m_min, m_max=m_max
    )

    # Récupération des valeurs ajustées
    mu_pb_val = res_pb.params[mu_pb]["value"]
    mu_pb_err = res_pb.params[mu_pb]["hesse"]["error"]
    c2_pb_val = res_pb.params[c2_pb]["value"]

    # Nombre de candidats prédit par le modèle parabolique
    N_modele_pb = mod_pb.ext_pdf(centres).numpy() * largeur_classe

    # Calcul des pulls et du chi2 réduit (6 paramètres : mu, sigma, c1, c2, n_sig, n_bkg)
    pulls_pb = (N_modele_pb - N_obs) / erreurs
    chi2_pb = np.sum(pulls_pb**2)
    nddl_pb = len(pulls_pb) - 6
    chi2_reduit_pb = chi2_pb / nddl_pb

    print("Masse D0 (Gauss + Parabole) :", round(mu_pb_val, 2),
          "+/-", round(mu_pb_err, 2), "MeV/c^2")
    print("Courbure parabole c2 :", round(c2_pb_val, 4))
    print("Chi2 :", chi2_pb)
    print("Degrés de liberté :", nddl_pb)
    print("Chi2 réduit (Gauss + Parabole) :", chi2_reduit_pb,
          "(contre", chi2_reduit_lin, "pour le fond linéaire)")

    # Représentation graphique du fit avec bruit de fond parabolique
    m = np.linspace(m_min, m_max, 1000)

    plt.figure(figsize=(8.5, 5.2))
    plt.hist(masses_pb, bins=bornes_fit, histtype="step",
             color=COULEUR_DONNEES, linewidth=1.4,
             label="Données expérimentales")

    plt.plot(m, mod_pb.ext_pdf(m).numpy() * largeur_classe,
             color=COULEUR_FIT,
             label=f"Modèle total (Gauss + Parabole, $\\chi^2/\\mathrm{{nddl}} = {chi2_reduit_pb:.2f}$)")

    plt.plot(m, sig_pb.ext_pdf(m).numpy() * largeur_classe,
             "--", color=COULEUR_SIGNAL, label="Signal ($D^0$)")

    plt.plot(m, bkg_pb.ext_pdf(m).numpy() * largeur_classe,
             "-.", color=COULEUR_FOND, label="Bruit de fond (Parabole)")

    plt.xlabel("Masse reconstruite $D^0$ [MeV/$c^2$]")
    plt.ylabel(f"Candidats / {largeur_classe:.1f} MeV/$c^2$")
    plt.title("Ajustement de la masse du $D^0$ - fond parabolique négatif")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_masse_parabole.png", dpi=300)
    plt.show()

    # Représentation des pulls
    plt.figure(figsize=(8.5, 4.5))
    plt.axhspan(-2, 2, color="#F3F4F6", alpha=0.8, label="Zone $\\pm 2\\sigma$")
    plt.axhspan(-1, 1, color="#E5E7EB", alpha=0.9, label="Zone $\\pm 1\\sigma$")
    plt.bar(centres, pulls_pb, width=largeur_classe,
            color=COULEUR_FIT, alpha=0.75, edgecolor="white", linewidth=0.5,
            label="Pulls")
    plt.axhline(0, color=COULEUR_DONNEES, linestyle="--", linewidth=1.2)
    plt.ylim(-4, 4)
    plt.xlabel("Masse reconstruite $D^0$ [MeV/$c^2$]")
    plt.ylabel("Pull")
    plt.title("Pulls du fit avec bruit de fond parabolique")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_masse_parabole.png", dpi=300)
    plt.show()

    # %% 61. Vérification des sWeights manuels par rapport à hepstats

    # Calcul manuel des poids sWeight de signal
    poids_signal_manuel = calcul_sweights_manuel(
        sig_model_splot,
        bkg_model_splot,
        df_splot["D0_MM"],
        result_masse_splot.params[n_sig_splot]["value"],
        result_masse_splot.params[n_bkg_splot]["value"]
    )

    # Écart maximal entre le calcul manuel et hepstats
    ecart_max = np.max(np.abs(poids_signal_manuel - poids_signal))
    print("Écart max entre sWeights manuels et hepstats :", f"{ecart_max:.2e}")

    # %% 62. Extraction du signal temporel par soustraction des bandes latérales

    # Paramètres du pic de masse issu du fit sPlot
    mu_sp_val = result_masse_splot.params[mu_splot]["value"]
    sigma_sp_val = result_masse_splot.params[sigma_splot]["value"]

    # Fenêtre du pic à +/- 3 sigma et bandes latérales au-delà de +/- 4 sigma
    min_pic = mu_sp_val - 3 * sigma_sp_val
    max_pic = mu_sp_val + 3 * sigma_sp_val
    max_bg_gauche = mu_sp_val - 4 * sigma_sp_val
    min_bg_droite = mu_sp_val + 4 * sigma_sp_val

    # Facteur d'échelle alpha : rapport du bruit intégré sous le pic sur celui des bandes latérales
    int_bruit_pic = bkg_model_splot.integrate(
        limits=(min_pic, max_pic)
    ).numpy().item()

    int_bruit_side = (
        bkg_model_splot.integrate(limits=(m_min, max_bg_gauche)).numpy().item() +
        bkg_model_splot.integrate(limits=(min_bg_droite, m_max)).numpy().item()
    )

    alpha_sb = int_bruit_pic / int_bruit_side
    print("Facteur d'échelle alpha (bandes latérales) :", alpha_sb)

    # Sélection des candidats dans le pic et dans les bandes latérales
    df_sb_pic = df_splot[
        (df_splot["D0_MM"] >= min_pic) &
        (df_splot["D0_MM"] <= max_pic)
    ]

    df_sb_side = df_splot[
        ((df_splot["D0_MM"] >= m_min) & (df_splot["D0_MM"] <= max_bg_gauche)) |
        ((df_splot["D0_MM"] >= min_bg_droite) & (df_splot["D0_MM"] <= m_max))
    ]

    # Histogrammes temporels sur les mêmes classes que sPlot
    h_pic, _ = np.histogram(df_sb_pic["D0_TAU"], bins=bornes_t)
    h_side, _ = np.histogram(df_sb_side["D0_TAU"], bins=bornes_t)

    # Soustraction du bruit de fond pondéré et incertitudes quadratiques
    h_sig_sb = h_pic - alpha_sb * h_side
    err_sig_sb = np.sqrt(h_pic + (alpha_sb ** 2) * h_side)

    # Comparaison graphique sPlot vs bandes latérales en échelle logarithmique
    masque_sig_pos = N_sig_t > 0
    masque_sb_pos = h_sig_sb > 0

    plt.figure(figsize=(8.5, 5.2))

    plt.errorbar(centres_t[masque_sig_pos], N_sig_t[masque_sig_pos],
                 yerr=erreur_sig_t[masque_sig_pos],
                 fmt="o", color=COULEUR_SIGNAL, markersize=4, capsize=2,
                 label="Méthode sPlot")

    plt.errorbar(centres_t[masque_sb_pos], h_sig_sb[masque_sb_pos],
                 yerr=err_sig_sb[masque_sb_pos],
                 fmt="^", color=COULEUR_SECONDAIRE, markersize=4.5, capsize=2,
                 label="Soustraction bandes latérales")

    plt.yscale("log")
    plt.ylim(bottom=0.5)
    plt.xlabel("Temps de désintégration $D^0$ [ns]")
    plt.ylabel(f"Candidats de signal / {(bornes_t[1] - bornes_t[0]) * 1e6:.1f} fs (échelle log)")
    plt.title("Extraction du signal $D^0$ : sPlot vs Bandes latérales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/comparaison_splot_vs_sideband.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    executer()