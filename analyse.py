import csv
import matplotlib.pyplot as plt

def charger_csv(chemin):
    with open(chemin, newline="") as f:
        lecteur = csv.reader(f)
        noms = [n.strip() for n in next(lecteur)]   # enlève les espaces des noms
        lignes = [[float(x.strip()) for x in l] for l in lecteur if l]  # ignore les lignes vides
    colonnes = {nom: [l[i] for l in lignes] for i, nom in enumerate(noms)}
    return noms, colonnes

# ---------- Boîte à moustaches ----------
def quantile(v, q):
    """v doit être trié. Interpolation linéaire."""
    pos = q * (len(v) - 1)
    i = int(pos)
    frac = pos - i
    if i + 1 < len(v):
        return v[i] + frac * (v[i + 1] - v[i])
    return v[i]

def stats_boite(valeurs):
    v = sorted(valeurs)
    q1, med, q3 = quantile(v, 0.25), quantile(v, 0.5), quantile(v, 0.75)
    iqr = q3 - q1
    borne_bas, borne_haut = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mous_bas = min(x for x in v if x >= borne_bas)
    mous_haut = max(x for x in v if x <= borne_haut)
    aberrants = [x for x in v if x < borne_bas or x > borne_haut]
    return q1, med, q3, mous_bas, mous_haut, aberrants

def dessiner_boite(ax, valeurs, titre):
    q1, med, q3, mb, mh, ab = stats_boite(valeurs)
    ax.add_patch(plt.Rectangle((0.25, q1), 0.5, q3 - q1,
                               facecolor="lightblue", edgecolor="black"))
    ax.plot([0.25, 0.75], [med, med], color="red", lw=2)      # médiane
    ax.plot([0.5, 0.5], [mb, q1], "k-")                        # moustache basse
    ax.plot([0.5, 0.5], [q3, mh], "k-")                        # moustache haute
    ax.plot([0.4, 0.6], [mb, mb], "k-")                        # capuchons
    ax.plot([0.4, 0.6], [mh, mh], "k-")
    ax.plot([0.5] * len(ab), ab, "o", mfc="none", color="black")  # aberrants
    marge = 0.05 * (max(valeurs) - min(valeurs))
    ax.set_xlim(0, 1)
    ax.set_ylim(min(valeurs) - marge, max(valeurs) + marge)
    ax.set_xticks([])
    ax.set_title(f"{titre}\n({len(ab)} aberrants)")

# ---------- Corrélation de Pearson ----------
def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    return cov / (vx * vy) ** 0.5

def matrice_correlation(noms, colonnes):
    return [[pearson(colonnes[a], colonnes[b]) for b in noms] for a in noms]

def dessiner_matrice(noms, matrice):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrice, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(noms)))
    ax.set_yticks(range(len(noms)))
    ax.set_xticklabels(noms, rotation=45, ha="right")
    ax.set_yticklabels(noms)
    for i in range(len(noms)):
        for j in range(len(noms)):
            ax.text(j, i, f"{matrice[i][j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Matrice de corrélation (Pearson)")
    plt.tight_layout()
    plt.savefig("fig3_corr.png", dpi=150)

# ---------- Main ----------
if __name__ == "__main__":
    noms, colonnes = charger_csv("data/heart.csv")

    # 1) Boîtes à moustaches des variables numériques continues
    numeriques = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(numeriques), figsize=(14, 5))
    for ax, nom in zip(axes, numeriques):
        dessiner_boite(ax, colonnes[nom], nom)
    plt.tight_layout()
    plt.savefig("fig1_boxplots.png", dpi=150)

    # 2) Matrice de corrélation (toutes les colonnes, cible incluse)
    dessiner_matrice(noms, matrice_correlation(noms, colonnes))

    # 3) Corrélation de chaque variable avec la cible
    for nom in sorted(noms, key=lambda n: pearson(colonnes[n], colonnes["target"])):
        print(f"{nom:10s} {pearson(colonnes[nom], colonnes['target']):+.3f}")

    plt.show()