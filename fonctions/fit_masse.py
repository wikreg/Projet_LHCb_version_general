# -*- coding: utf-8 -*-
"""
Fonctions d'ajustement de la distribution de masse du D0.
(Issues des cellules 30 et 34 du script initial)
"""

import zfit


# %% Fonction fit_masse avec bruit de fond uniforme (cellule 30)

def fit_masse_uniforme(df):

    # Sélection de l'intervalle de masse
    m_min = 1820
    m_max = 1910
    masses = df["D0_MM"]
    masses = masses[(masses >= m_min) & (masses <= m_max)]

    # Préparation des données
    obs = zfit.Space("D0_MM", limits=(m_min, m_max))
    data = zfit.Data.from_numpy(obs=obs, array=masses.to_numpy())

    # Paramètres de la gaussienne
    mu = zfit.Parameter("mu_D0", 1865, 1850, 1880)
    sigma = zfit.Parameter("sigma_D0", 8, 1, 30)

    # Nombre de candidats
    N = len(masses)
    n_sig = zfit.Parameter("n_sig", 0.7*N, 0, 2*N)
    n_bkg = zfit.Parameter("n_bkg", 0.3*N, 0, 2*N)

    # Modèles du signal et du bruit de fond
    sig_model = zfit.pdf.Gauss(obs=obs, mu=mu, sigma=sigma, extended=n_sig)
    bkg_model = zfit.pdf.Uniform(low=m_min, high=m_max, obs=obs)
    bkg_model = bkg_model.create_extended(n_bkg)

    model = zfit.pdf.SumPDF([sig_model, bkg_model])

    # Définition de la likelihood
    nll = zfit.loss.ExtendedUnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    return result


# %% Fonction fit_masse avec bruit de fond linéaire renvoyant S et B (cellule 34)

def fit_masse(df):

    # Sélection de l'intervalle de masse
    m_min = 1820
    m_max = 1910
    masses = df["D0_MM"]
    masses = masses[(masses >= m_min) & (masses <= m_max)]

    # Préparation des données
    obs = zfit.Space("D0_MM", limits=(m_min, m_max))
    data = zfit.Data.from_numpy(obs=obs, array=masses.to_numpy())

    # Paramètres de la gaussienne
    mu = zfit.Parameter("mu_D0", 1865, 1850, 1880)
    sigma = zfit.Parameter("sigma_D0", 8, 1, 30)

    # Nombres de candidats
    N = len(masses)
    n_sig = zfit.Parameter("n_sig", 0.7*N, 0, 2*N)
    n_bkg = zfit.Parameter("n_bkg", 0.3*N, 0, 2*N)

    # Paramètre du bruit de fond linéaire
    pente = zfit.Parameter("pente", 0, -0.9, 0.9)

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

    # Calcul du signal et du fond sous le pic
    S = sig_model.ext_integrate(limits=(1855, 1875)).numpy().item()
    B = bkg_model.ext_integrate(limits=(1855, 1875)).numpy().item()

    return S, B
