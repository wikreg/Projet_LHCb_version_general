# -*- coding: utf-8 -*-
"""
Paramètres globaux du projet (chemin des données et style graphique).
"""

import matplotlib.pyplot as plt

# Chemin vers le fichier ROOT des données expérimentales
CHEMIN_DONNEES = "donnees/MasterclassData_2012_all.root"

# Palette de couleurs adaptée à un compte rendu sur fond blanc
COULEUR_DONNEES = "#1A1A1A"      # données expérimentales
COULEUR_FIT = "#005AB5"          # modèle total, FOM, pulls
COULEUR_SIGNAL = "#DC3220"       # signal D0
COULEUR_FOND = "#009E73"         # Vert émeraude bruit de fond
COULEUR_SECONDAIRE = "#D97706"   # comparaison / bandes latérales

# Configuration globale de Matplotlib pour toutes les figures
plt.rcParams.update({
    "figure.figsize": (8.5, 5.2),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.0,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.grid": True,
    "grid.color": "#CCCCCC",
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "lines.linewidth": 2.0,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "legend.framealpha": 0.95,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})