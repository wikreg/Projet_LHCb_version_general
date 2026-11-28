# -*- coding: utf-8 -*-
"""
Partie 7 (Section 3.7) : Étude avancée
- Ajustement de masse avec bruit de fond parabolique négatif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from fonctions.etudes_avancees import fit_masse_parabole_bkg
from scripts import part3_fit_masse


def executer(df_selection_dira=None, N_obs=None, centres=None, erreurs=None,
             bornes_fit=None, largeur_classe=None, chi2_reduit_lin=None):

    # Récupération des résultats de la partie 3 si lancé seul
    if df_selection_dira is None or N_obs is None:
        (df_selection_dira, N_obs, centres, erreurs,
         bornes_fit, largeur_classe, chi2_reduit_lin) = part3_fit_masse.executer()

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

    plt.figure(figsize=(8, 5))
    plt.hist(masses_pb, bins=bornes_fit, histtype="step",
             color="black", label="Données expérimentales")

    plt.plot(m, mod_pb.ext_pdf(m).numpy() * largeur_classe,
             label="Modèle total")

    plt.plot(m, sig_pb.ext_pdf(m).numpy() * largeur_classe,
             "--", label="Signal")

    plt.plot(m, bkg_pb.ext_pdf(m).numpy() * largeur_classe,
             "--", label="Bruit de fond (Parabole)")

    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats par classe")
    plt.title("Ajustement de la masse du D0 - fond parabolique négatif")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_masse_parabole.png", dpi=300)
    plt.show()

    # Représentation des pulls
    plt.figure(figsize=(8, 5))
    plt.plot(centres, pulls_pb, "o", markersize=4)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Pull")
    plt.title("Pulls du fit avec bruit de fond parabolique")
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_masse_parabole.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    executer()