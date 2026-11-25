# -*- coding: utf-8 -*-
"""
Partie 5 : Mesure de la durée de vie du D0 (fit exponentiel simple
et fit avec modèle temporel du bruit de fond) (cellules 42 à 50).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import zfit
import hist
from fonctions.donnees import dessine_branche
from scripts import part2_selections


def executer(df_selection_dira=None):

    if df_selection_dira is None:
        _, df_selection_dira = part2_selections.executer()

    # %% 42. Préparation des données pour la durée de vie

    # Application de notre sélection optimisée
    df_selection_finale = df_selection_dira[
        df_selection_dira["D0_MINIPCHI2"] < 50
    ].copy()

    # Récupération des temps de désintégration
    temps = df_selection_finale["D0_TAU"]

    # Vérification des données
    print("Nombre de candidats :", len(temps))
    print("Temps minimum :", temps.min())
    print("Temps maximum :", temps.max())
    print("Temps négatifs :", (temps < 0).sum())

    # Histogramme des temps de désintégration
    dessine_branche(df_selection_finale, "D0_TAU", bins=100)

    # %% 43. Premier fit de la durée de vie du D0

    # Intervalle de temps étudié
    t_min = 0.00015
    t_max = 0.011

    # Préparation des données
    temps_fit = temps[(temps >= t_min) & (temps <= t_max)]
    obs = zfit.Space("D0_TAU", limits=(t_min, t_max))
    data = zfit.Data.from_numpy(obs=obs, array=temps_fit.to_numpy())

    # Paramètre de l'exponentielle
    lam = zfit.Parameter("lambda_tau", -2000, -20000, -10)

    # Modèle exponentiel
    model = zfit.pdf.Exponential(lam=lam, obs=obs)

    # Définition de la likelihood
    nll = zfit.loss.UnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    # Calcul de la durée de vie
    tau = -1 / lam.numpy()

    print(result)
    print("Durée de vie ajustée :", tau)

    # %% 44. Comparaison du fit exponentiel avec les données

    # Bornes de l'histogramme
    bornes_t = np.linspace(t_min, 0.003, 81)
    largeur_t = bornes_t[1] - bornes_t[0]

    # Points pour tracer le modèle
    t = np.linspace(t_min, 0.003, 1000)

    # Nombre total de candidats utilisés pour le fit
    N = len(temps_fit)

    # Histogramme expérimental
    plt.figure(figsize=(8, 5))
    plt.hist(temps_fit, bins=bornes_t, histtype="step",
             color="black", label="Données expérimentales")

    # Modèle exponentiel ajusté
    plt.plot(t, N * model.pdf(t).numpy() * largeur_t,
             label="Modèle exponentiel")

    # Mise en forme
    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Nombre de candidats par classe")
    plt.title("Ajustement de la durée de vie du D0")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_tau_simple.png", dpi=300)
    plt.show()

    # %% 45. Pulls et chi2 du fit exponentiel

    # Nombre de candidats observés
    N_obs_t, bornes = np.histogram(temps_fit, bins=bornes_t)

    # Centre de chaque classe
    centres_t = (bornes[:-1] + bornes[1:]) / 2

    # Nombre de candidats prédit par le modèle
    N_modele_t = N * model.pdf(centres_t).numpy() * largeur_t

    # Calcul des pulls (classes non vides)
    masque = N_obs_t > 0
    pulls_t = (N_modele_t[masque] - N_obs_t[masque]) / np.sqrt(N_obs_t[masque])

    # Calcul du chi2 réduit
    chi2_t = np.sum(pulls_t**2)
    nddl_t = np.sum(masque) - 1
    chi2_reduit_t = chi2_t / nddl_t

    print("Chi2 :", chi2_t)
    print("Degrés de liberté :", nddl_t)
    print("Chi2 réduit :", chi2_reduit_t)

    # Représentation des pulls
    plt.figure(figsize=(8, 5))
    plt.plot(centres_t[masque], pulls_t, "o", markersize=4)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Pull")
    plt.title("Pulls du fit exponentiel")
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_tau_simple.png", dpi=300)
    plt.show()

    # %% 46. Étude de la durée de vie du bruit de fond

    # Échantillon enrichi en signal
    df_pic_t = df_selection_finale[
        (df_selection_finale["D0_MM"] >= 1855) &
        (df_selection_finale["D0_MM"] < 1875)
    ].copy()

    # Échantillon enrichi en bruit de fond
    df_fond_t = df_selection_finale[
        ((df_selection_finale["D0_MM"] >= 1820) &
         (df_selection_finale["D0_MM"] < 1840)) |
        ((df_selection_finale["D0_MM"] >= 1890) &
         (df_selection_finale["D0_MM"] < 1910))
    ].copy()

    # Comparaison des distributions temporelles
    dessine_branche(
        df_pic_t, "D0_TAU",
        bins=np.linspace(t_min, 0.003, 81),
        df2=df_fond_t
    )

    # %% 47. Modèle temporel du bruit de fond

    # Temps des candidats dans les régions latérales
    temps_fond = df_fond_t["D0_TAU"]

    # Histogramme sur l'intervalle du fit
    hist_fond = hist.Hist(
        hist.axis.Regular(100, t_min, t_max, name="D0_TAU")
    )

    hist_fond.fill(D0_TAU=temps_fond.to_numpy())

    # Création du modèle à partir de l'histogramme
    bkg_model_t = zfit.pdf.HistogramPDF(hist_fond)

    # Vérifications
    print("Candidats du fond :", len(temps_fond))
    print("Classes non vides :", np.count_nonzero(hist_fond.values()))
    print("Modèle du bruit de fond créé")

    # %% 48. Fit de la durée de vie avec signal et bruit de fond

    # Conservation du résultat du premier fit exponentiel
    result_exp_simple = result

    # Données dans la région du pic de masse
    temps_pic = df_pic_t["D0_TAU"]
    N = len(temps_pic)

    # Préparation des données
    obs = zfit.Space("D0_TAU", limits=(t_min, t_max))
    data = zfit.Data.from_numpy(obs=obs, array=temps_pic.to_numpy())

    # Paramètres
    lam = zfit.Parameter("lambda_tau_signal", -2500, -20000, -10)
    n_sig = zfit.Parameter("n_sig_tau", 0.8*N, 0, 2*N)
    n_bkg = zfit.Parameter("n_bkg_tau", 0.2*N, 0, 2*N)

    # Modèles du signal et du bruit de fond
    sig_model = zfit.pdf.Exponential(lam=lam, obs=obs,
                                     extended=n_sig)

    bkg_model = zfit.pdf.HistogramPDF(hist_fond, extended=n_bkg)
    bkg_model = bkg_model.to_unbinned()

    # Modèle complet
    model = zfit.pdf.SumPDF([sig_model, bkg_model])

    # Définition de la likelihood
    nll = zfit.loss.ExtendedUnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    # Durée de vie
    tau = -1 / lam.numpy()

    print(result)
    print("Durée de vie ajustée :", tau)
    print("Fit valide :", result.valid)

    # %% 49. Représentation du fit temporel avec bruit de fond

    # Bornes et centres des classes
    bornes = hist_fond.axes[0].edges
    centres = (bornes[:-1] + bornes[1:]) / 2
    largeur = bornes[1] - bornes[0]

    # Contributions du signal et du bruit de fond
    N_signal = sig_model.ext_pdf(centres).numpy() * largeur
    N_fond = bkg_model.ext_pdf(centres).numpy() * largeur
    N_total = N_signal + N_fond

    # Histogramme des données
    plt.figure(figsize=(8, 5))
    plt.hist(temps_pic, bins=bornes, histtype="step",
             color="black", label="Données expérimentales")

    # Courbes ajustées
    plt.plot(centres, N_total, label="Modèle total")
    plt.plot(centres, N_signal, "--", label="Signal")
    plt.plot(centres, N_fond, "--", label="Bruit de fond")

    # Mise en forme
    plt.xlim(t_min, 0.003)
    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Nombre de candidats par classe")
    plt.title("Fit de la durée de vie avec bruit de fond")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_tau_fond.png", dpi=300)
    plt.show()

    # %% 50. Pulls du fit temporel avec bruit de fond

    # Classes pour étudier la région principale
    bornes_t = np.linspace(t_min, 0.003, 41)
    centres_t = (bornes_t[:-1] + bornes_t[1:]) / 2

    # Nombre de candidats observés
    N_obs_t, _ = np.histogram(temps_pic, bins=bornes_t)

    # Nombre de candidats prédit dans chaque classe
    N_modele_t = np.array([
        model.ext_integrate(limits=(float(a), float(b))).numpy().item()
        for a, b in zip(bornes_t[:-1], bornes_t[1:])
    ])

    # Calcul des pulls pour les classes suffisamment remplies
    masque = N_obs_t >= 10
    pulls_t = (N_modele_t[masque] - N_obs_t[masque]) / np.sqrt(N_obs_t[masque])

    # Chi2 réduit approximatif
    chi2_t = np.sum(pulls_t**2)
    nddl_t = np.sum(masque) - 3
    chi2_reduit_t = chi2_t / nddl_t

    print("Chi2 :", chi2_t)
    print("Degrés de liberté approximatifs :", nddl_t)
    print("Chi2 réduit approximatif :", chi2_reduit_t)

    # Représentation des pulls
    plt.figure(figsize=(8, 5))
    plt.plot(centres_t[masque], pulls_t, "o", markersize=4)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Temps de désintégration D0_TAU")
    plt.ylabel("Pull")
    plt.title("Pulls du fit temporel avec bruit de fond")
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_tau_fond.png", dpi=300)
    plt.show()

    return df_selection_finale


if __name__ == "__main__":
    executer()