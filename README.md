# Détection des fraudes par carte bancaire

Projet de machine learning qui repère les transactions frauduleuses parmi 1,6 million d'achats par carte. Il compare 4 modèles et propose une interface web pour tester une transaction.

![Test d'une transaction suspecte](docs/test-transaction.png)

## Résultats

Mesurés sur le jeu de test : 555 719 transactions, dont 2 145 fraudes.

| Modèle | Type | Precision | Recall | F1 | PR-AUC |
|--------|------|-----------|--------|----|--------|
| **Random Forest** | Supervisé | **0,882** | **0,771** | **0,822** | **0,873** |
| Régression Logistique | Supervisé | 0,332 | 0,502 | 0,400 | 0,207 |
| Isolation Forest | Non supervisé | 0,295 | 0,401 | 0,340 | 0,174 |
| K-Means | Non supervisé | 0,269 | 0,363 | 0,309 | 0,133 |

Le Random Forest détecte **1 653 fraudes sur 2 145**, avec seulement **222 fausses alertes**.

L'accuracy n'est pas utilisée pour choisir le modèle : les fraudes représentent moins de 1 % des données, donc un modèle qui répond toujours « normale » atteint 99,6 % sans détecter une seule fraude.

## Démarche

1. **Exploration** : les fraudes se concentrent la nuit (22h à 3h) et sur des montants élevés.
2. **Nettoyage** : suppression des colonnes inutiles et conversion des types.
3. **Création de variables** : achat de nuit, distance client-commerçant, montant par rapport aux habitudes de la carte, temps depuis l'achat précédent.
4. **Préparation** : encodage et standardisation, appris sur le jeu d'entraînement uniquement.
5. **Déséquilibre des classes** : pondération des classes pour les modèles supervisés.
6. **Choix du seuil** : optimisé sur une partie de validation, jamais sur le jeu de test, pour les modèles supervisés.
7. **Comparaison** : modèles supervisés et non supervisés sur le même jeu de test.

Tout le détail est dans [`detection_fraude.ipynb`](detection_fraude.ipynb).

## Lancer l'application

Prérequis : Python 3.12. Les modèles entraînés sont inclus, il n'est pas nécessaire de télécharger les données.

```bash
git clone https://github.com/meriem-codes/D-tection-des-fraudes-financi-res.git detection-fraude
cd detection-fraude
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur **http://localhost:8501**.

## Aperçu

| Exploration des données | Comparaison des modèles |
|---|---|
| ![Exploration](docs/exploration.png) | ![Comparaison](docs/comparaison-modeles.png) |

## Technologies

Python, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Streamlit

## Données

Source : [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Kaggle). Ce sont des transactions **simulées** : aucun client réel n'y figure.

Les fichiers CSV sont trop volumineux pour GitHub. Le notebook utilise une version dont les colonnes, les catégories et le sexe ont été traduits en français, et dont le fichier d'entraînement contient 1 048 575 lignes. Il ne fonctionne donc pas directement avec les fichiers originaux de Kaggle.

## Structure

```
app.py                  Interface web (Streamlit)
detection_fraude.ipynb  Analyse complète et entraînement
modele_*.joblib         Modèles entraînés
seuil_*.joblib          Seuils de décision
preprocesseur.joblib    Encodage et standardisation
interface/              Fichiers utilisés par l'application
```

## Limites

- Les données sont simulées : les performances seraient à vérifier sur de vraies transactions.
- Dans l'application, le verdict final est un vote des 4 modèles. Le Random Forest seul reste le plus fiable, et il départage en cas d'égalité.
