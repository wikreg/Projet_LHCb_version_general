# -*- coding: utf-8 -*-
"""
Partie 3 : Ajustements de la masse du D0 (fond uniforme et fond linéaire),
pulls et chi2 réduit (cellules 22 à 34).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import zfit
from fonctions.fit_masse import fit_masse
from scripts import part2_selections


def executer(df_selection_dira=None):

    if df_selection_dira is None:
        _, df_selection_dira = part2_selections.executer()

    # %% 22. Préparation des données pour le fit de masse

    # Définition de l'intervalle de masse
    m_min = 1820
    m_max = 1910

    # Sélection des masses dans cet intervalle
    masses_fit = df_selection_dira["D0_MM"]
    masses_fit = masses_fit[(masses_fit >= m_min) & (masses_fit <= m_max)]

    # Préparation des données pour zfit
    obs_masse = zfit.Space("D0_MM", limits=(m_min, m_max))
    data_masse = zfit.Data.from_numpy(obs=obs_masse, array=masses_fit.to_numpy())

    # Vérification
    print("Nombre de candidats pour le fit :", len(masses_fit))

    # %% 23. Définition du modèle gaussien pour le signal

    # Paramètres de la gaussienne
    mu = zfit.Parameter("mu_D0", 1865, 1850, 1880)
    sigma = zfit.Parameter("sigma_D0", 8, 1, 30)

    # Modèle du signal
    modele_signal = zfit.pdf.Gauss(obs=obs_masse, mu=mu, sigma=sigma)

    print("Modèle gaussien créé")

    # %% 24. Définition du modèle du bruit de fond

    # Modèle uniforme du bruit de fond
    modele_fond = zfit.pdf.Uniform(low=m_min, high=m_max, obs=obs_masse)

    print("Modèle du bruit de fond créé")

    # %% 25. Construction du modèle complet

    # Nombre total de candidats à ajuster
    N = len(masses_fit)

    # Paramètres du nombre de candidats
    n_sig = zfit.Parameter("n_sig", 0.7*N, 0, 2*N)
    n_bkg = zfit.Parameter("n_bkg", 0.3*N, 0, 2*N)

    # Association des nombres de candidats aux modèles
    signal_etendu = modele_signal.create_extended(n_sig)
    fond_etendu = modele_fond.create_extended(n_bkg)

    # Combinaison des deux modèles
    modele_total = zfit.pdf.SumPDF([signal_etendu, fond_etendu])

    print("Modèle complet créé")

    # %% 26. Ajustement de la distribution de masse

    # Correspondance avec les variables déjà créées
    model = modele_total
    data = data_masse

    # Définition de la likelihood à minimiser
    nll = zfit.loss.ExtendedUnbinnedNLL(model=model, data=data)

    # Algorithme de minimisation
    minimizer = zfit.minimize.Minuit()

    # Minimisation
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    # Affichage des résultats
    print(result)

    # %% 27. Comparaison du fit avec les données expérimentales

    # Définition des classes et des points des courbes
    bornes_fit = np.linspace(m_min, m_max, 91)
    largeur_classe = bornes_fit[1] - bornes_fit[0]
    m = np.linspace(m_min, m_max, 1000)

    # Histogramme des données expérimentales
    plt.figure(figsize=(8, 5))
    plt.hist(masses_fit, bins=bornes_fit, histtype="step",
             color="black", label="Données expérimentales")

    # Courbes du modèle ajusté
    plt.plot(m, model.ext_pdf(m).numpy() * largeur_classe,
             label="Modèle total")

    plt.plot(m, signal_etendu.ext_pdf(m).numpy() * largeur_classe,
             "--", label="Signal")

    plt.plot(m, fond_etendu.ext_pdf(m).numpy() * largeur_classe,
             "--", label="Bruit de fond")

    # Mise en forme
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats par classe")
    plt.title("Ajustement de la masse du D0")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_masse_uniforme.png", dpi=300)
    plt.show()

    # %% 28. Calcul et représentation des pulls

    # Nombre de candidats observés dans chaque classe
    N_obs, bornes = np.histogram(masses_fit, bins=bornes_fit)

    # Centre de chaque classe
    centres = (bornes[:-1] + bornes[1:]) / 2

    # Nombre de candidats prédit par le modèle
    N_modele = model.ext_pdf(centres).numpy() * largeur_classe

    # Incertitudes statistiques sur les données
    erreurs = np.sqrt(N_obs)

    # Calcul des pulls
    pulls = (N_modele - N_obs) / erreurs

    # Représentation graphique
    plt.figure(figsize=(8, 5))
    plt.plot(centres, pulls, "o", markersize=4)
    plt.axhline(0, color="black", linestyle="--")

    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Pull")
    plt.title("Pulls du fit de masse")
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_masse_uniforme.png", dpi=300)
    plt.show()

    # %% 29. Calcul du chi2 réduit du fit de masse

    # Somme des carrés des pulls
    chi2 = np.sum(pulls**2)

    # Nombre de degrés de liberté
    nddl = len(pulls) - 4

    # Calcul du chi2 réduit
    chi2_reduit = chi2 / nddl

    # Affichage
    print("Chi2 :", chi2)
    print("Degrés de liberté :", nddl)
    print("Chi2 réduit :", chi2_reduit)

    # %% 31. Ajustement de masse avec un bruit de fond linéaire

    # Conservation des résultats du premier fit
    result_uniforme = result
    model_uniforme = model
    chi2_uniforme = chi2_reduit

    # Données déjà préparées
    obs = obs_masse
    data = data_masse
    N = len(masses_fit)

    # Paramètres de la gaussienne
    mu = zfit.Parameter("mu_D0_lin", 1865, 1850, 1880)
    sigma = zfit.Parameter("sigma_D0_lin", 8, 1, 30)

    # Nombres de candidats
    n_sig = zfit.Parameter("n_sig_lin", 0.7*N, 0, 2*N)
    n_bkg = zfit.Parameter("n_bkg_lin", 0.3*N, 0, 2*N)

    # Paramètre de pente du bruit de fond
    pente = zfit.Parameter("pente", 0, -0.9, 0.9)

    # Modèles
    sig_model = zfit.pdf.Gauss(obs=obs, mu=mu, sigma=sigma,
                              extended=n_sig)

    bkg_model = zfit.pdf.Chebyshev(obs=obs, coeffs=[pente],
                                   extended=n_bkg)

    model = zfit.pdf.SumPDF([sig_model, bkg_model])

    # Définition de la likelihood à minimiser
    nll = zfit.loss.ExtendedUnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    # Affichage des résultats
    print(result)

    # %% 32. Pulls et chi2 du modèle linéaire

    # Nombre de candidats prédit par le modèle linéaire
    N_modele_lin = model.ext_pdf(centres).numpy() * largeur_classe

    # Calcul des pulls
    pulls_lin = (N_modele_lin - N_obs) / erreurs

    # Calcul du chi2
    chi2_lin = np.sum(pulls_lin**2)

    # Nombre de degrés de liberté
    nddl_lin = len(pulls_lin) - 5

    # Chi2 réduit
    chi2_reduit_lin = chi2_lin / nddl_lin

    print("Chi2 :", chi2_lin)
    print("Degrés de liberté :", nddl_lin)
    print("Chi2 réduit :", chi2_reduit_lin)

    # Représentation des pulls
    plt.figure(figsize=(8, 5))
    plt.plot(centres, pulls_lin, "o", markersize=4)
    plt.axhline(0, color="black", linestyle="--")
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Pull")
    plt.title("Pulls du fit avec bruit de fond linéaire")
    plt.grid(alpha=0.3)
    plt.savefig("figures/pulls_masse_lineaire.png", dpi=300)
    plt.show()

    # %% 33. Représentation du fit avec bruit de fond linéaire

    # Points pour tracer les courbes
    m = np.linspace(m_min, m_max, 1000)

    # Histogramme expérimental
    plt.figure(figsize=(8, 5))
    plt.hist(masses_fit, bins=bornes_fit, histtype="step",
             color="black", label="Données expérimentales")

    # Modèle total
    plt.plot(m, model.ext_pdf(m).numpy() * largeur_classe,
             label="Modèle total")

    # Signal
    plt.plot(m, sig_model.ext_pdf(m).numpy() * largeur_classe,
             "--", label="Signal")

    # Bruit de fond linéaire
    plt.plot(m, bkg_model.ext_pdf(m).numpy() * largeur_classe,
             "--", label="Bruit de fond linéaire")

    # Mise en forme
    plt.xlabel("Masse reconstruite D0_MM")
    plt.ylabel("Nombre de candidats par classe")
    plt.title("Ajustement de la masse du D0 - fond linéaire")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig("figures/fit_masse_lineaire.png", dpi=300)
    plt.show()

    # %% 34. Test de la fonction fit_masse renvoyant S et B

    S, B = fit_masse(df_selection_dira)

    print("Signal sous le pic :", S)
    print("Bruit de fond sous le pic :", B)
    print("FOM :", S / np.sqrt(S + B))

    return (df_selection_dira, N_obs, centres, erreurs,
            bornes_fit, largeur_classe, chi2_reduit_lin)


if __name__ == "__main__":
    executer()