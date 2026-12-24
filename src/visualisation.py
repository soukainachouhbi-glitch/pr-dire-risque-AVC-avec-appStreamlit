"""Tous les graphiques de l'application (Plotly)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import COULEURS

GRIS = "#666666"
BLEUS = ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"]
DIVERGENT = [[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]]


def _style(fig, hauteur=380):
    fig.update_layout(height=hauteur, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color="#191919", size=13),
                      legend=dict(orientation="h", y=-0.22, x=0))
    fig.update_xaxes(gridcolor="#e7e7e7", linecolor="#c2c2c2", zeroline=False)
    fig.update_yaxes(gridcolor="#e7e7e7", linecolor="#c2c2c2", zeroline=False)
    return fig


def _couleurs(classes):
    return {c: COULEURS[i % len(COULEURS)] for i, c in enumerate(classes)}


def _avec_classe(df, colonnes, classe):
    donnees = df[colonnes].copy()
    donnees["classe"] = classe.astype(str).values
    return donnees, sorted(donnees["classe"].unique())


def barres_classes(tableau):
    classes = list(tableau["classe"])
    fig = px.bar(tableau, x="effectif", y="classe", color="classe", orientation="h",
                 color_discrete_map=_couleurs(classes),
                 text=[f"{e} ({p} %)" for e, p in zip(tableau["effectif"], tableau["pourcentage"])])
    fig.update_traces(textposition="auto")
    fig.update_yaxes(type="category")
    fig.update_layout(showlegend=False, title="Répartition des classes")
    return _style(fig, 240)


def histogramme(df, colonne, classe, en_pourcentage=True):
    donnees, classes = _avec_classe(df, [colonne], classe)
    fig = px.histogram(donnees, x=colonne, color="classe", barmode="overlay", opacity=0.6, nbins=40,
                       histnorm="percent" if en_pourcentage else None,
                       category_orders={"classe": classes}, color_discrete_map=_couleurs(classes))
    fig.update_layout(title=f"Distribution de {colonne} par classe",
                      yaxis_title="% de la classe" if en_pourcentage else "effectif")
    return _style(fig)


def boite(df, colonne, classe):
    donnees, classes = _avec_classe(df, [colonne], classe)
    fig = px.box(donnees, x="classe", y=colonne, color="classe",
                 category_orders={"classe": classes}, color_discrete_map=_couleurs(classes))
    fig.update_xaxes(type="category")
    fig.update_layout(showlegend=False, title=f"Boîte à moustaches de {colonne}")
    return _style(fig)


def barres_modalites(df, colonne, classe, en_pourcentage=False):
    donnees, classes = _avec_classe(df, [colonne], classe)
    donnees[colonne] = donnees[colonne].astype(object).where(donnees[colonne].notna(), "(manquant)").astype(str)
    comptes = donnees.groupby([colonne, "classe"]).size().reset_index(name="effectif")
    comptes["pourcentage"] = 100 * comptes["effectif"] / comptes.groupby(colonne)["effectif"].transform("sum")
    y = "pourcentage" if en_pourcentage else "effectif"
    fig = px.bar(comptes, x=colonne, y=y, color="classe", barmode="group",
                 text=comptes[y].map(lambda v: f"{v:.1f} %" if en_pourcentage else f"{v:.0f}"),
                 category_orders={"classe": classes}, color_discrete_map=_couleurs(classes))
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(type="category")
    fig.update_layout(title=f"{colonne} par classe",
                      yaxis_title="% de la modalité" if en_pourcentage else "effectif")
    return _style(fig)


def correlations(df, colonnes):
    matrice = df[colonnes].apply(pd.to_numeric, errors="coerce").corr().round(2)
    fig = px.imshow(matrice, text_auto=".2f", color_continuous_scale=DIVERGENT, zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(title="Matrice de corrélation (Pearson)")
    return _style(fig, max(380, 45 * len(colonnes) + 120))


def nuage(df, x, y, classe):
    donnees, classes = _avec_classe(df, list(dict.fromkeys([x, y])), classe)
    # La classe la plus rare est dessinée en dernier pour rester visible.
    ordre = donnees["classe"].value_counts().index.tolist()
    fig = px.scatter(donnees, x=x, y=y, color="classe", opacity=0.6,
                     category_orders={"classe": ordre}, color_discrete_map=_couleurs(classes))
    fig.update_traces(marker=dict(size=7))
    fig.update_layout(title=f"{y} en fonction de {x}")
    return _style(fig, 460)


def matrice_confusion(matrice, classes):
    fig = px.imshow(matrice, x=classes, y=classes, text_auto=True, color_continuous_scale=BLEUS, aspect="auto")
    fig.update_layout(title="Matrice de confusion", xaxis_title="classe prédite", yaxis_title="classe réelle",
                      coloraxis_showscale=False)
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category")
    return _style(fig, 340)


def courbes(series, titre, axe_x, axe_y, diagonale=False, niveau=None):
    """series : liste de (nom, x, y). Sert aux courbes ROC et précision-rappel."""
    fig = go.Figure()
    for i, (nom, x, y) in enumerate(series):
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=nom,
                                 line=dict(width=2, color=COULEURS[i % len(COULEURS)])))
    if diagonale:
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="hasard",
                                 line=dict(dash="dash", color=GRIS, width=1)))
    if niveau is not None:
        fig.add_hline(y=niveau, line_dash="dash", line_color=GRIS, line_width=1,
                      annotation_text=f"hasard ({niveau:.3f})", annotation_position="bottom left")
    fig.update_xaxes(range=[0, 1.01])
    fig.update_yaxes(range=[-0.03, 1.02])
    fig.update_layout(title=titre, xaxis_title=axe_x, yaxis_title=axe_y)
    return _style(fig, 460)


def courbe_validation(tableau, parametre, score):
    """Score d'apprentissage et de validation selon un hyperparamètre."""
    abscisses = tableau[parametre].astype(str)
    fig = go.Figure()
    for i, (nom, col) in enumerate([("apprentissage", "score apprentissage"), ("validation croisée", "score validation")]):
        fig.add_trace(go.Scatter(x=abscisses, y=tableau[col], mode="lines+markers", name=nom,
                                 line=dict(width=2, color=COULEURS[i]), marker=dict(size=8)))
    fig.update_xaxes(type="category")
    fig.update_layout(title="Diagnostic du sur-apprentissage", xaxis_title=parametre, yaxis_title=score)
    return _style(fig, 400)


def barres_importance(tableau, titre):
    donnees = tableau.sort_values("importance")
    erreur = donnees["écart-type"] if "écart-type" in donnees else None
    fig = go.Figure(go.Bar(x=donnees["importance"], y=donnees["variable"], orientation="h",
                           marker_color=COULEURS[0],
                           error_x=dict(type="data", array=erreur, color=GRIS) if erreur is not None else None))
    fig.update_layout(title=titre, xaxis_title="importance")
    return _style(fig, max(300, 32 * len(donnees) + 110))


def barres_probabilites(classes, probabilites):
    fig = go.Figure(go.Bar(x=probabilites, y=classes, orientation="h",
                           marker_color=[COULEURS[i % len(COULEURS)] for i in range(len(classes))],
                           text=[f"{p:.2f}" for p in probabilites], textposition="auto"))
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(type="category")
    fig.update_layout(title="Probabilité de chaque classe", xaxis_title="probabilité estimée")
    return _style(fig, 280)
