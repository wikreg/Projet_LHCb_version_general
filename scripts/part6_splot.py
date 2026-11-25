# -*- coding: utf-8 -*-
"""
Partie 6 : Méthode sPlot, calcul des sWeights et fit pondéré de la durée
de vie (cellules 51 à 59).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import zfit
from hepstats.splot import compute_sweights
from scripts import part5_duree_de_vie


def executer(df_selection_finale=None):

    if df_selection_finale is None:
        df_selection_finale = part5_duree_de_vie.executer()

    # Bornes temporelles cohérentes avec la partie 5
    t_min = 0.00015
    t_max = 0.011

    # %% 51. Préparation des données pour la méthode sPlot

    # Sélection des candidats dans l'intervalle de masse
    df_splot = df_selection_finale[
        (df_selection_finale["D0_MM"] >= 1820) &
        (df_selection_finale["D0_MM"] <= 1910)
    ].copy()

    # Vérification
    print("Nombre de candidats :", len(df_splot))
    print(df_splot[["D0_MM", "D0_TAU"]].head())

    # %% 52. Fit de masse pour la méthode sPlot

    # Préparation des données
    m_min = 1820
    m_max = 1910
    obs = zfit.Space("D0_MM", limits=(m_min, m_max))
    data = zfit.Data.from_numpy(obs=obs, array=df_splot["D0_MM"].to_numpy())

    # Paramètres de la gaussienne
    mu = zfit.Parameter("mu_splot", 1865, 1850, 1880)
    sigma = zfit.Parameter("sigma_splot", 8, 1, 30)

    # Nombre de candidats
    N = len(df_splot)
    n_sig = zfit.Parameter("n_sig_splot", 0.7*N, 0, 2*N)
    n_bkg = zfit.Parameter("n_bkg_splot", 0.3*N, 0, 2*N)

    # Paramètre du bruit de fond linéaire
    pente = zfit.Parameter("pente_splot", 0, -0.9, 0.9)

    # Modèles
    sig_model = zfit.pdf.Gauss(obs=obs, mu=mu, sigma=sigma,
                              extended=n_sig)
    bkg_model = zfit.pdf.Chebyshev(obs=obs, coeffs=[pente],
                                   extended=n_bkg)

    model = zfit.pdf.SumPDF([sig_model, bkg_model])

    # Définition de la likelihood
    nll = zfit.loss.ExtendedUnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    # Affichage
    print(result)

    # %% 53. Calcul des sWeights

    # Calcul des poids à partir du fit de masse
    sweights = compute_sweights(model, data)

    # Récupération des poids du signal et du bruit de fond
    poids_signal = sweights[n_sig]
    poids_fond = sweights[n_bkg]

    # Ajout des poids au DataFrame
    df_splot["poids_signal"] = poids_signal
    df_splot["poids_fond"] = poids_fond

    # Vérification des résultats
    print("Nombre de poids :", len(poids_signal))
    print("Somme des poids du signal :", np.sum(poids_signal))
    print("Somme des poids du fond :", np.sum(poids_fond))

    print(df_splot[["D0_MM", "D0_TAU",
                    "poids_signal", "poids_fond"]].head())

    # %% 54. Distributions temporelles avec les sWeights

    # Bornes et centres des classes
    bornes_t = np.linspace(t_min, 0.003, 41)
    centres_t = (bornes_t[:-1] + bornes_t[1:]) / 2

    # Temps de désintégration
    temps_splot = df_splot["D0_TAU"].to_numpy()

    # Histogrammes pondérés
    N_sig_t, _ = np.histogram(
        temps_splot, bins=bornes_t, weights=poids_signal
    )

    N_fond_t, _ = np.histogram(
        temps_splot, bins=bornes_t, weights=poids_fond
    )

    # Incertitudes statistiques : racine de la somme des poids au carré
    erreur_sig_t = np.sqrt(np.histogram(
        temps_splot, bins=bornes_t, weights=poids_signal**2
    )[0])

    erreur_fond_t = np.sqrt(np.histogram(
        temps_splot, bins=bornes_t, weights=poids_fond**2
    )[0])

    # Représentation graphique
    plt.figure(figsize=(8, 5))

    plt.errorbar(centres_t, N_sig_t, yerr=erreur_sig_t,
                 fmt="o", markersize=3, capsize=2,
                 label="Signal pondéré")

    plt.errorbar(centres_t, N_fond_t, yerr=erreur_fond_t,
                 fmt="o", markersize=3, capsize=2,
                 label="Bruit de fond pondéré")

    plt.axhline(0, color="gray", linestyle="--")
    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Nombre pondéré de candidats")
    plt.title("Distributions temporelles avec sWeights")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/distributions_tau_sweights.png", dpi=300)
    plt.show()

    # %% 55. Vérification masse-temps dans les régions latérales

    # Région latérale gauche
    df_gauche = df_splot[
        (df_splot["D0_MM"] >= 1820) &
        (df_splot["D0_MM"] < 1840)
    ]

    # Région latérale droite
    df_droite = df_splot[
        (df_splot["D0_MM"] >= 1890) &
        (df_splot["D0_MM"] <= 1910)
    ]

    print("Candidats à gauche :", len(df_gauche))
    print("Candidats à droite :", len(df_droite))

    # Comparaison des distributions temporelles normalisées
    bornes_t = np.linspace(t_min, 0.003, 41)

    plt.figure(figsize=(8, 5))

    plt.hist(df_gauche["D0_TAU"], bins=bornes_t,
             density=True, histtype="step",
             label="Région latérale gauche")

    plt.hist(df_droite["D0_TAU"], bins=bornes_t,
             density=True, histtype="step",
             label="Région latérale droite")

    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Densité normalisée")
    plt.title("Comparaison temporelle des régions latérales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/comparaison_bandes_laterales.png", dpi=300)
    plt.show()

    # %% 56. Fit de la durée de vie avec les sWeights

    # Conservation du fit de masse
    result_masse_splot = result
    model_masse_splot = model

    # Préparation des données temporelles pondérées
    obs = zfit.Space("D0_TAU", limits=(t_min, t_max))

    data = zfit.Data.from_numpy(
        obs=obs,
        array=df_splot["D0_TAU"].to_numpy(),
        weights=df_splot["poids_signal"].to_numpy()
    )

    # Modèle exponentiel du signal
    lam = zfit.Parameter("lambda_tau_splot", -2500, -20000, -10)
    model = zfit.pdf.Exponential(lam=lam, obs=obs)

    # Likelihood pondérée
    nll = zfit.loss.UnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des incertitudes avec correction pour les poids
    hesse = result.hesse(weightcorr="asymptotic")

    # Durée de vie ajustée
    tau_splot = -1 / lam.numpy()

    print(result)
    print("Durée de vie avec sPlot :", tau_splot)
    print("Fit valide :", result.valid)

    # %% 57. Représentation du fit avec sWeights

    # Bornes et centres des classes
    bornes_t = np.linspace(t_min, 0.003, 41)
    centres_t = (bornes_t[:-1] + bornes_t[1:]) / 2

    # Histogramme du signal pondéré
    N_sig_t, _ = np.histogram(
        df_splot["D0_TAU"], bins=bornes_t,
        weights=df_splot["poids_signal"]
    )

    # Incertitudes statistiques
    erreur_sig_t = np.sqrt(np.histogram(
        df_splot["D0_TAU"], bins=bornes_t,
        weights=df_splot["poids_signal"]**2
    )[0])

    # Nombre total pondéré du signal
    N = np.sum(poids_signal)

    # Prédiction du modèle dans chaque classe
    N_modele_t = np.array([
        N * model.integrate(
            limits=(float(a), float(b))
        ).numpy().item()
        for a, b in zip(bornes_t[:-1], bornes_t[1:])
    ])

    # Représentation graphique
    plt.figure(figsize=(8, 5))

    plt.errorbar(centres_t, N_sig_t, yerr=erreur_sig_t,
                 fmt="o", markersize=4, capsize=2,
                 label="Signal pondéré (sPlot)")

    plt.stairs(N_modele_t, bornes_t,
               label="Modèle exponentiel ajusté")

    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Nombre pondéré de candidats")
    plt.title("Ajustement de la durée de vie avec sPlot")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_tau_splot.png", dpi=300)
    plt.show()

    # %% 58. Pulls du fit temporel avec sPlot

    # Conservation des classes suffisamment remplies
    masque = (erreur_sig_t > 0) & (N_modele_t >= 10)

    # Calcul des pulls
    pulls_splot = (
        (N_modele_t[masque] - N_sig_t[masque])
        / erreur_sig_t[masque]
    )

    # Chi2 approximatif
    chi2_splot = np.sum(pulls_splot**2)

    # On retire approximativement deux degrés de liberté :
    # la pente ajustée et la normalisation estimée
    nddl_splot = np.sum(masque) - 2

    chi2_reduit_splot = chi2_splot / nddl_splot

    print("Chi2 :", chi2_splot)
    print("Degrés de liberté approximatifs :", nddl_splot)
    print("Chi2 réduit approximatif :", chi2_reduit_splot)

    # Représentation des pulls
    plt.figure(figsize=(8, 5))

    plt.plot(centres_t[masque], pulls_splot,
             "o", markersize=4)

    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Pull")
    plt.title("Pulls du fit temporel avec sPlot")
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_tau_splot.png", dpi=300)
    plt.show()

    # %% 59. Contribution de chaque classe au chi2 sPlot

    # Contribution individuelle au chi2
    contributions = pulls_splot**2

    # Indices des 5 plus grandes contributions
    indices = np.argsort(contributions)[-5:][::-1]

    # Centres des classes utilisées
    temps_classes = centres_t[masque]

    print("Les 5 classes contribuant le plus au chi2 :")

    for i in indices:
        print(
            "Temps =", round(temps_classes[i], 7),
            "| Pull =", round(pulls_splot[i], 2),
            "| Contribution chi2 =", round(contributions[i], 2)
        )

    # Part de la plus grande contribution
    part = 100 * contributions[indices[0]] / chi2_splot

    print("Part de la classe dominante :", round(part, 1), "%")

    return (df_splot, result_masse_splot, sig_model, bkg_model,
            mu, sigma, n_sig, n_bkg, poids_signal,
            bornes_t, centres_t, N_sig_t, erreur_sig_t)


if __name__ == "__main__":
    executer()