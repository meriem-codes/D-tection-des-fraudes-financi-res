# ============================================================
# Interface web : Détection des fraudes par carte bancaire
# Lancement : streamlit run app.py
# ============================================================
import numpy as np
import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Détection des fraudes bancaires", page_icon="🔍", layout="wide")


# ------------------------------------------------------------
# 1. Chargement des modèles et des fichiers (une seule fois, grâce au cache)
# ------------------------------------------------------------
@st.cache_resource
def charger_fichiers():
    fichiers = {
        "preprocesseur": joblib.load("preprocesseur.joblib"),
        "lr": joblib.load("modele_regression_logistique.joblib"),
        "seuil_lr": joblib.load("seuil_regression_logistique.joblib"),
        "rf": joblib.load("modele_random_forest.joblib"),
        "seuil_rf": joblib.load("seuil_random_forest.joblib"),
        "iso": joblib.load("modele_isolation_forest.joblib"),
        "km": joblib.load("modele_kmeans.joblib"),
        "seuil_km": joblib.load("seuil_kmeans.joblib"),
        "frequences": joblib.load("interface/frequences.joblib"),
        "valeurs_typiques": joblib.load("interface/valeurs_typiques.joblib"),
        "listes": joblib.load("interface/listes_choix.joblib"),
        "chiffres": joblib.load("interface/chiffres_exploration.joblib"),
        "colonnes": joblib.load("interface/colonnes.joblib"),
        "tableau_final": pd.read_csv("interface/tableau_final.csv", index_col=0),
        "importances": pd.read_csv("interface/importances.csv", index_col=0).iloc[:, 0],
    }
    return fichiers


f = charger_fichiers()
chiffres = f["chiffres"]


# ------------------------------------------------------------
# 2. Menu de navigation
# ------------------------------------------------------------
st.sidebar.title("🔍 Détection des fraudes")
page = st.sidebar.radio("Navigation", ["🏠 Accueil", "📊 Exploration des données",
                                       "🤖 Comparaison des modèles", "🧪 Tester une transaction"])
st.sidebar.markdown("---")
st.sidebar.caption("Projet Data Mining et analyse prédictive · Sujet 4 : Détection de fraudes financières")


# ============================================================
# PAGE 1 : ACCUEIL
# ============================================================
if page == "🏠 Accueil":
    st.title("🔍 Détection des transactions frauduleuses par carte bancaire")
    st.markdown("""
    **Objectif :** développer un système intelligent capable de détecter automatiquement les transactions
    frauduleuses, en analysant les **caractéristiques des transactions**, les **habitudes des titulaires de cartes**
    et les **informations géographiques**.
    """)

    total = chiffres["nb_train"] + chiffres["nb_test"]
    fraudes = chiffres["fraudes_train"] + chiffres["fraudes_test"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions analysées", f"{total:,}".replace(",", " "))
    c2.metric("Fraudes", f"{fraudes:,}".replace(",", " "))
    c3.metric("Taux de fraude", f"{fraudes / total * 100:.2f} %")
    c4.metric("Modèles comparés", "4")

    st.subheader("Démarche du projet")
    st.markdown("""
    1. **Compréhension du problème** : classification binaire (fraude / normale)
    2. **Exploration des données** : 1,6 million de transactions, aucune valeur manquante
    3. **Analyse du déséquilibre** : seulement 0,57 % de fraudes → l'accuracy est trompeuse
    4. **Nettoyage** : suppression des colonnes inutiles, conversion des types
    5. **Feature engineering** : heure, achat de nuit, âge, distance, habitudes de la carte
    6. **Séparation X / y** et **pipeline** (encodage + standardisation)
    7. **Modèles supervisés** : Régression Logistique, Random Forest
    8. **Modèles non supervisés** : Isolation Forest, K-Means
    9. **Comparaison** avec des métriques adaptées : Precision, Recall, F1, PR-AUC
    """)

    st.info("💡 Utilisez le menu à gauche pour explorer les données, comparer les modèles "
            "ou tester une transaction en direct.")


# ============================================================
# PAGE 2 : EXPLORATION DES DONNÉES
# ============================================================
elif page == "📊 Exploration des données":
    st.title("📊 Exploration des données")

    c1, c2 = st.columns(2)
    c1.metric("Montant médian d'une transaction normale", f"{chiffres['montant_median'][0]:.0f} $")
    c2.metric("Montant médian d'une fraude", f"{chiffres['montant_median'][1]:.0f} $",
              delta=f"× {chiffres['montant_median'][1] / chiffres['montant_median'][0]:.0f}", delta_color="inverse")

    st.subheader("⚖️ Déséquilibre des classes")
    st.markdown(f"Dans le jeu d'entraînement, il y a **{chiffres['fraudes_train']:,} fraudes** sur "
                f"**{chiffres['nb_train']:,} transactions** (soit "
                f"**{chiffres['fraudes_train'] / chiffres['nb_train'] * 100:.2f} %**). "
                "Un modèle qui répondrait toujours « normale » aurait plus de 99 % d'accuracy sans détecter "
                "aucune fraude : c'est pourquoi on utilise la Precision, le Recall, le F1 et la PR-AUC.".replace(",", " "))

    st.subheader("⏰ Taux de fraude selon l'heure (%)")
    taux_heure = pd.Series(chiffres["taux_par_heure"]).sort_index()
    st.bar_chart(taux_heure, x_label="Heure", y_label="Taux de fraude (%)", color="#C44E52")
    st.markdown("➡️ Les fraudes se concentrent **la nuit, entre 22h et 3h** (environ 19 fois plus fréquentes qu'en journée).")

    st.subheader("🛒 Taux de fraude par catégorie (%)")
    taux_cat = pd.Series(chiffres["taux_par_categorie"]).sort_values(ascending=False)
    st.bar_chart(taux_cat, x_label="Catégorie", y_label="Taux de fraude (%)", color="#4C72B0")
    st.markdown("➡️ Les achats **en ligne** et l'**épicerie en magasin** sont les plus touchés.")

    st.subheader("💳 Habitudes de la carte")
    st.markdown("""
    - Une fraude vaut en médiane **environ 5 fois le montant habituel** de la carte.
    - Elle survient en moyenne **1,3 heure** après l'achat précédent (contre 4,6 heures pour un achat normal) :
      les fraudeurs achètent **en rafale**.
    - La **distance** entre le client et le commerçant ne distingue pas les fraudes dans ce jeu de données simulé.
    """)


# ============================================================
# PAGE 3 : COMPARAISON DES MODÈLES
# ============================================================
elif page == "🤖 Comparaison des modèles":
    st.title("🤖 Comparaison des modèles")

    tableau = f["tableau_final"]
    st.subheader("Résultats sur le jeu de test (555 719 transactions, 2 145 fraudes)")
    st.dataframe(tableau.style.format(precision=3).highlight_max(
        subset=["Precision", "Recall", "F1", "PR-AUC"], color="#c8e6c9"), width="stretch")

    st.subheader("F1-score et PR-AUC par modèle")
    st.bar_chart(tableau[["F1", "PR-AUC"]], stack=False, y_label="Score")

    st.subheader("🔑 Variables les plus importantes (Random Forest)")
    st.bar_chart(f["importances"].head(10).sort_values(ascending=False), horizontal=True, color="#4C72B0")
    st.markdown("➡️ Le **montant**, le **montant inhabituel pour la carte** (`ratio_montant`) et l'**achat de nuit** "
                "sont les variables qui trahissent le plus une fraude. Plusieurs d'entre elles ont été créées "
                "lors du feature engineering.")

    st.subheader("Supervisé vs non supervisé")
    st.markdown("""
    | Critère | Supervisé (Random Forest) | Non supervisé (Isolation Forest, K-Means) |
    |---|---|---|
    | Besoin d'étiquettes | ✅ Oui | ❌ Non |
    | Performance (F1) | ⭐ Élevée (≈ 0,82) | Faible (≈ 0,31 à 0,34) |
    | Nouveaux types de fraude | ⚠️ Risque de les rater | ✅ Peut les repérer s'ils sont inhabituels |
    """)
    st.success("🏆 **Le Random Forest est le meilleur modèle** : il détecte la grande majorité des fraudes "
               "avec très peu de fausses alertes. En pratique, une banque le combinerait avec une méthode "
               "non supervisée, qui servirait de filet de sécurité pour les fraudes inédites.")


# ============================================================
# PAGE 4 : TESTER UNE TRANSACTION
# ============================================================
elif page == "🧪 Tester une transaction":
    st.title("🧪 Tester une transaction")
    st.markdown("Saisissez les informations d'une transaction : les 4 modèles indiquent s'ils la jugent frauduleuse.")

    # --- Exemples pré-remplis ---
    exemples = {
        "Achat normal": dict(montant=25.0, categorie="epicerie_magasin", heure=14, jour=2, montant_habituel=40.0,
                             heures_derniere=6.0, nb_avant=600, premiere_fois=False),
        "Achat suspect": dict(montant=950.0, categorie="shopping_en_ligne", heure=2, jour=4, montant_habituel=35.0,
                              heures_derniere=0.3, nb_avant=300, premiere_fois=True),
    }
    choix = st.radio("Remplir avec un exemple :", ["Achat normal", "Achat suspect"], horizontal=True)
    ex = exemples[choix]
    vt = f["valeurs_typiques"]
    listes = f["listes"]
    jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

    with st.form("formulaire"):
        st.markdown("**💰 La transaction**")
        c1, c2, c3, c4 = st.columns(4)
        montant = c1.number_input("Montant ($)", min_value=0.5, value=ex["montant"], step=10.0, key=f"m{choix}")
        categorie = c2.selectbox("Catégorie", listes["categories"],
                                 index=listes["categories"].index(ex["categorie"]), key=f"c{choix}")
        heure = c3.slider("Heure", 0, 23, ex["heure"], key=f"h{choix}")
        jour = c4.selectbox("Jour", range(7), index=ex["jour"], format_func=lambda j: jours[j], key=f"j{choix}")

        st.markdown("**💳 Les habitudes de la carte**")
        c1, c2, c3, c4 = st.columns(4)
        montant_habituel = c1.number_input("Montant moyen habituel ($)", min_value=0.5,
                                           value=ex["montant_habituel"], step=5.0, key=f"mh{choix}")
        heures_derniere = c2.number_input("Heures depuis l'achat précédent", min_value=0.0,
                                          value=ex["heures_derniere"], step=0.5, key=f"hd{choix}")
        nb_avant = c3.number_input("Nombre d'achats déjà faits", min_value=0, value=ex["nb_avant"],
                                   step=10, key=f"nb{choix}")
        premiere_fois = c4.checkbox("1ʳᵉ fois dans cette catégorie", value=ex["premiere_fois"], key=f"p{choix}")

        with st.expander("👤 Client et géographie (valeurs typiques par défaut)"):
            c1, c2, c3 = st.columns(3)
            age = c1.number_input("Âge du client", 13, 100, int(vt["age"]))
            sexe = c2.selectbox("Sexe", ["Femme", "Homme"])
            etat = c3.selectbox("État (domicile)", listes["etats"])
            c1, c2, c3 = st.columns(3)
            distance = c1.number_input("Distance client – commerçant (km)", 0.0, 500.0, round(vt["distance_km"], 1))
            population = c2.number_input("Population de la ville", 10, 3_000_000, int(vt["population_ville"]))
            commercant = c3.selectbox("Commerçant", listes["commercants"])
            profession = st.selectbox("Profession du client", listes["professions"])

        analyser = st.form_submit_button("🔍 Analyser la transaction", type="primary", width="stretch")

    if analyser:
        # --- Préparer la transaction exactement comme dans le notebook ---
        freq = f["frequences"]
        ligne = {
            "log_montant": np.log1p(montant),
            "heure": heure,
            "jour_semaine": jour,
            "achat_nuit": int(heure in [22, 23, 0, 1, 2, 3]),
            "age": age,
            "distance_km": distance,
            "population_ville": population,
            "nb_transactions_avant": nb_avant,
            "ratio_montant": montant / montant_habituel,
            "heures_depuis_derniere": heures_derniere,
            "premiere_fois_categorie": int(premiere_fois),
            "categorie": categorie,
            "sexe": sexe,
            "commercant_freq": freq["commercant"].get(commercant, 0),
            "profession_freq": freq["profession"].get(profession, 0),
            "etat_freq": freq["etat"].get(etat, 0),
        }
        prep = f["preprocesseur"]
        X = pd.DataFrame([ligne])[list(prep.feature_names_in_)]           # mêmes colonnes, même ordre qu'à l'entraînement
        X_prep = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
        X_anom = X_prep[f["colonnes"]["colonnes_anomalie"]]

        # --- Prédictions des 4 modèles ---
        proba_rf = f["rf"].predict_proba(X_prep)[0, 1]
        proba_lr = f["lr"].predict_proba(X_prep)[0, 1]
        fraude_iso = f["iso"].predict(X_anom)[0] == -1
        score_iso = -f["iso"].score_samples(X_anom)[0]
        distance_km_centre = f["km"].transform(X_anom).min(axis=1)[0]

        resultats = [
            ("🌲 Random Forest", "Supervisé", proba_rf >= f["seuil_rf"], f"Probabilité de fraude : {proba_rf:.0%}"),
            ("📈 Régression Logistique", "Supervisé", proba_lr >= f["seuil_lr"], f"Probabilité de fraude : {proba_lr:.0%}"),
            ("🌳 Isolation Forest", "Non supervisé", fraude_iso, f"Score d'anomalie : {score_iso:.2f}"),
            ("📍 K-Means", "Non supervisé", distance_km_centre >= f["seuil_km"],
             f"Distance au centre : {distance_km_centre:.2f} (seuil {f['seuil_km']:.2f})"),
        ]

        # --- Verdict principal (Random Forest, le meilleur modèle) ---
        st.markdown("---")
        if resultats[0][2]:
            st.error(f"### 🚨 Transaction suspecte : fraude probable ({proba_rf:.0%} selon le Random Forest)")
        else:
            st.success(f"### ✅ Transaction normale ({proba_rf:.0%} de probabilité de fraude selon le Random Forest)")

        st.markdown(f"Ratio montant / habitude : **{montant / montant_habituel:.1f}** · "
                    f"Achat de nuit : **{'oui' if ligne['achat_nuit'] else 'non'}**")

        # --- Avis de chaque modèle ---
        colonnes = st.columns(4)
        for col, (nom, type_modele, est_fraude, detail) in zip(colonnes, resultats):
            with col:
                st.markdown(f"**{nom}**  \n*{type_modele}*")
                if est_fraude:
                    st.error("🚨 Fraude")
                else:
                    st.success("✅ Normale")
                st.caption(detail)

        # --- Verdict final par vote majoritaire (méthode d'ensemble) ---
        st.markdown("---")
        st.subheader("🗳️ Verdict final : vote majoritaire des 4 modèles")

        votes_fraude = sum(1 for (_, _, est_fraude, _) in resultats if est_fraude)
        votes_normale = len(resultats) - votes_fraude

        st.markdown(f"**{votes_fraude}** vote(s) « fraude » contre **{votes_normale}** vote(s) « normale »")

        if votes_fraude > votes_normale:
            st.error(f"### 🚨 Fraude ({votes_fraude} modèles sur 4)")
        elif votes_normale > votes_fraude:
            st.success(f"### ✅ Transaction normale ({votes_normale} modèles sur 4)")
        else:
            # égalité 2 contre 2 : le Random Forest (meilleur modèle) départage
            if resultats[0][2]:
                st.warning("### ⚠️ Égalité 2-2 : le Random Forest départage → fraude probable")
            else:
                st.warning("### ⚠️ Égalité 2-2 : le Random Forest départage → transaction normale")
