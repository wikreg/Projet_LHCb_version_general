# -*- coding: utf-8 -*-
"""
Fonction pour l'étude avancée (section 3.7) :
- Fit de masse avec bruit de fond parabolique négatif
"""

import zfit


# %% Fonction fit_masse avec bruit de fond parabolique négatif

def fit_masse_parabole_bkg(df, branche="D0_MM", m_min=1820, m_max=1910):

    # Sélection de l'intervalle de masse
    masses = df[branche]
    masses = masses[(masses >= m_min) & (masses <= m_max)]

    # Préparation des données
    obs = zfit.Space(branche, limits=(m_min, m_max))
    data = zfit.Data.from_numpy(obs=obs, array=masses.to_numpy())

    # Paramètres de la gaussienne (signal)
    mu = zfit.Parameter("mu_parab", 1865.0, 1850.0, 1880.0)
    sigma = zfit.Parameter("sigma_parab", 8.0, 1.0, 25.0)

    # Paramètres de la parabole (Chebyshev ordre 2, c2 <= 0 pour parabole négative)
    c1 = zfit.Parameter("c1_parab", -0.1, -0.5, 0.5)
    c2 = zfit.Parameter("c2_parab", -0.05, -0.5, 0.0)

    # Nombres de candidats
    N = len(masses)
    n_sig = zfit.Parameter("n_sig_parab", 0.7 * N, 0, 2 * N)
    n_bkg = zfit.Parameter("n_bkg_parab", 0.3 * N, 0, 2 * N)

    # Modèles du signal et du bruit de fond parabolique
    sig_model = zfit.pdf.Gauss(obs=obs, mu=mu, sigma=sigma,
                               extended=n_sig)
    bkg_model = zfit.pdf.Chebyshev(obs=obs, coeffs=[c1, c2],
                                   extended=n_bkg)
    model = zfit.pdf.SumPDF([sig_model, bkg_model])

    # Définition de la likelihood
    nll = zfit.loss.ExtendedUnbinnedNLL(model=model, data=data)

    # Minimisation
    minimizer = zfit.minimize.Minuit()
    result = minimizer.minimize(nll).update_params()

    # Calcul des erreurs
    hesse = result.hesse()

    return (result, model, sig_model, bkg_model, masses,
            mu, sigma, c1, c2, n_sig, n_bkg)