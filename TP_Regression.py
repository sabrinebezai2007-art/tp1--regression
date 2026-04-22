# ============================================
# TP : Régression Linéaire et Logistique
# ============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score

print("=" * 50)
print("TP RÉGRESSION - MACHINE LEARNING")
print("=" * 50)

# ========== PARTIE 1 : RÉGRESSION LINÉAIRE ==========
print("\n1. RÉGRESSION LINÉAIRE (Prédiction MPG)")
print("-" * 40)

# Données Auto MPG
data_mpg = {
    'MPG': [18, 15, 18, 16, 17, 15, 14, 14, 14, 15, 24, 22, 18, 21, 27, 26, 25, 24, 25, 26],
    'Displacement': [307, 350, 318, 304, 302, 429, 454, 440, 455, 390, 113, 198, 199, 200, 97, 97, 110, 107, 104, 121],
    'Horsepower': [130, 165, 150, 150, 140, 198, 220, 215, 225, 190, 95, 95, 97, 85, 88, 46, 87, 90, 95, 113],
    'Weight': [3504, 3693, 3436, 3433, 3449, 4341, 4354, 4312, 4425, 3850, 2372, 2833, 2774, 2587, 2130, 1835, 2672, 2430, 2375, 2234]
}
df = pd.DataFrame(data_mpg)

X = df[['Displacement', 'Horsepower', 'Weight']]
y = df['MPG']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=20)

model_lin = LinearRegression()
model_lin.fit(X_train, y_train)

predictions = model_lin.predict(X_test)
r2 = r2_score(y_test, predictions)

print(f"Précision du modèle (R²) : {r2:.4f}")
print("(Plus R² est proche de 1, meilleur est le modèle)")

# ========== PARTIE 2 : RÉGRESSION LOGISTIQUE ==========
print("\n2. RÉGRESSION LOGISTIQUE (Prédiction Admission)")
print("-" * 40)

# Données Admission
data_admit = {
    'admit': [0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    'gre': [380, 660, 800, 640, 520, 760, 560, 400, 540, 700, 800, 440, 540, 700, 580, 620, 640, 680, 600, 620],
    'gpa': [3.61, 3.67, 4.0, 3.19, 2.93, 3.15, 2.98, 3.08, 3.93, 3.92, 3.35, 3.22, 3.43, 3.37, 3.32, 3.33, 3.67, 3.85, 3.59, 3.62],
    'prestige': [3, 3, 1, 4, 4, 4, 1, 2, 3, 4, 3, 1, 3, 4, 2, 2, 3, 3, 2, 4]
}
df2 = pd.DataFrame(data_admit)

# Transformer 'prestige' en variables binaires
dummies = pd.get_dummies(df2['prestige'], prefix='prestige')
X2 = df2[['gre', 'gpa']].join(dummies)
y2 = df2['admit']

X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y2, test_size=0.3, random_state=1)

model_log = LogisticRegression(max_iter=1000)
model_log.fit(X_train2, y_train2)

y_pred = model_log.predict(X_test2)
accuracy = accuracy_score(y_test2, y_pred)

print(f"Précision du modèle : {accuracy:.4f}")
print("(Plus la précision est proche de 1, meilleur est le modèle)")

print("\n" + "=" * 50)
print("TP TERMINÉ AVEC SUCCÈS !")
print("=" * 50)

# Afficher les coefficients du modèle logistique
print("\n3. DÉTAILS DU MODÈLE LOGISTIQUE")
print("-" * 40)
print(f"Intercept : {model_log.intercept_[0]:.4f}")
print("Coefficients :")
for i, col in enumerate(X2.columns):
    print(f"  {col} : {model_log.coef_[0][i]:.4f}")
