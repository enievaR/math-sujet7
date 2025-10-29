"""
PREDICTION DU PENDULE AMORTI (EDO + LSTM)
-----------------------------------------
Comparaison intégrateurs Euler / RK4 + Prédiction LSTM
"""

# ==========================================================
# 🧩 CONFIGURATION GLOBALE
# ==========================================================
CONFIG = {
    # ---- Pendule ----
    "alpha": 0.5,          # Coefficient d’amortissement (force de frottement)
    "omega0": 2.0,         # Fréquence propre du pendule (rad/s)
    "dt": 0.02,            # Pas de temps pour la simulation numérique
    "T_total": 20.0,       # Durée totale de chaque trajectoire (en secondes)

    # ---- Génération de données ----
    "n_traj": 30,           # Nombre de trajectoires simulées pour constituer le dataset
    "seq_len": 20,          # Longueur des séquences temporelles (fenêtres pour LSTM)
    "integrator": "mk4",  # Méthode d’intégration utilisée ("euler" ou "rk4")

    # ---- LSTM ----
    "epochs": 15,           # Nombre d’époques d’entraînement (1 époque = passage complet sur le dataset)
    "batch_size": 64,       # Taille des lots (nombre d’exemples traités avant mise à jour des poids)
    "lstm_units": 32,       # Nombre de neurones dans la couche LSTM
    "dense_units": 16,      # Nombre de neurones dans la couche dense finale
    "learning_rate": 0.001, # Taux d’apprentissage pour l’optimiseur Adam

    # ---- Reproductibilité ----
    "seed": 42              # Graine aléatoire pour obtenir les mêmes résultats à chaque exécution
}

# ==========================================================
# 📦 IMPORTS - bibliothèques nécessaires
# ==========================================================
import numpy as np                     # Calcul numérique vectorisé
import matplotlib.pyplot as plt        # Tracés et visualisations
import tensorflow as tf                # Framework pour le deep learning
from tensorflow.keras.models import Sequential  # Modèle séquentiel Keras
from tensorflow.keras.layers import LSTM, Dense # Couches LSTM et Dense (fully connected)
from sklearn.model_selection import train_test_split  # Séparation train/test
from sklearn.preprocessing import StandardScaler       # Normalisation des données
from sklearn.metrics import mean_squared_error, mean_absolute_error # Mesures d’erreur
import random                         # Générateur pseudo-aléatoire standard

# ==========================================================
# 🔧 INITIALISATION
# ==========================================================
np.random.seed(CONFIG["seed"])         # Fixe la graine pour NumPy
tf.random.set_seed(CONFIG["seed"])     # Fixe la graine pour TensorFlow
random.seed(CONFIG["seed"])            # Fixe la graine pour le module random

# On extrait les paramètres du dictionnaire CONFIG pour plus de lisibilité
alpha = CONFIG["alpha"]
omega0 = CONFIG["omega0"]
dt = CONFIG["dt"]
T_total = CONFIG["T_total"]
integrator = CONFIG["integrator"].lower()  # .lower() pour uniformiser ("Euler" ou "euler" → "euler")

# ==========================================================
# ⚙️ ÉQUATION DU PENDULE AMORTI (EDO)
# ==========================================================
def f(state):
    """
    Fonction représentant le système différentiel du pendule amorti :
        θ'' + αθ' + ω₀² sin(θ) = 0
    On la reformule sous forme d’un système du premier ordre :
        [θ'] = [θ_dot]
        [θ''] = [-α θ_dot - ω₀² sin(θ)]
    """
    theta, theta_dot = state  # Décomposition du vecteur d’état (angle, vitesse angulaire)
    return np.array([theta_dot, -alpha * theta_dot - (omega0**2) * np.sin(theta)])

def euler_step(state, dt):
    """
    Implémente le schéma d’Euler explicite :
    x_{n+1} = x_n + dt * f(x_n)
    Méthode simple mais peu précise si dt est grand.
    """
    return state + dt * f(state)

def rk4_step(state, dt):
    """
    Implémente le schéma de Runge–Kutta d’ordre 4 :
    plus précis que Euler, évalue la dérivée en 4 points intermédiaires.
    """
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

def simulate(initial_state, dt=dt, T=T_total, integrator=integrator):
    """
    Intègre l’équation différentielle dans le temps à partir d’un état initial donné.
    - initial_state : [θ₀, θ'_₀]
    - integrator : "euler" ou "rk4"
    Retourne :
      - t : vecteur temps
      - traj : trajectoire (θ, θ') dans le temps
    """
    steps = int(np.round(T / dt))        # Nombre total de pas de temps
    traj = np.zeros((steps + 1, 2))      # Matrice pour stocker les états (θ, θ')
    traj[0] = initial_state              # État initial
    for i in range(steps):               # Boucle d’intégration
        if integrator == "euler":
            traj[i+1] = euler_step(traj[i], dt)
        else:
            traj[i+1] = rk4_step(traj[i], dt)
    t = np.linspace(0, steps * dt, steps + 1)  # Génère le vecteur de temps associé
    return t, traj

# ==========================================================
# 📊 GÉNÉRATION DU DATASET
# ==========================================================
def gen_dataset(n_trajectories=CONFIG["n_traj"], integrator=integrator):
    """
    Génère plusieurs trajectoires du pendule amorti pour créer le jeu de données.
    Chaque trajectoire est calculée avec des conditions initiales aléatoires.
    """
    X_list = []  # Liste où chaque élément sera une série temporelle θ(t)
    for _ in range(n_trajectories):      # Boucle sur le nombre de trajectoires souhaitées
        theta0 = np.random.uniform(-2.5, 2.5)   # Angle initial aléatoire (rad)
        theta_dot0 = np.random.uniform(-1.5, 1.5)  # Vitesse initiale aléatoire (rad/s)
        _, traj = simulate([theta0, theta_dot0], dt=dt, T=T_total, integrator=integrator)
        X_list.append(traj[:, 0])        # On ne garde que θ(t) (l’angle), pas la vitesse
    return X_list

# On génère les trajectoires à partir des paramètres de CONFIG
trajectories = gen_dataset()

# ==========================================================
# 🧮 CONSTRUCTION DES SÉQUENCES POUR LE LSTM
# ==========================================================
seq_len = CONFIG["seq_len"]  # Longueur des fenêtres temporelles

def build_xy_from_trajectories(trajectories, seq_len):
    """
    Transforme les trajectoires en paires (X, y) pour l’entraînement :
    - X : séquences d’entrée de longueur seq_len
    - y : valeur de θ suivante (un pas en avant)
    """
    X, y = [], []
    for theta_series in trajectories:     # Parcours de chaque trajectoire simulée
        N = len(theta_series)
        for i in range(0, N - seq_len):   # Découpe en sous-séquences glissantes
            X.append(theta_series[i : i + seq_len])  # fenêtre d’entrée
            y.append(theta_series[i + seq_len])      # sortie : valeur suivante
    return np.array(X), np.array(y)

# Construction du dataset (X : entrées, y : cibles)
X, y = build_xy_from_trajectories(trajectories, seq_len)

# Ajout d’une dimension supplémentaire pour compatibilité avec LSTM : (samples, time_steps, features)
X = X[..., np.newaxis]
y = y[..., np.newaxis]

# Division du dataset en train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=CONFIG["seed"])

# ==========================================================
# ⚖️ NORMALISATION DES DONNÉES
# ==========================================================
# On standardise (moyenne = 0, écart-type = 1) pour faciliter l’apprentissage du réseau
scaler_X = StandardScaler().fit(X_train.reshape(-1, 1))
scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))

def scale(arr, scaler):
    """Applique le scaler à un tableau, en préservant sa forme d’origine"""
    return scaler.transform(arr.reshape(-1, 1)).reshape(arr.shape)

# Application de la normalisation sur train/test
X_train_s = scale(X_train, scaler_X)
X_test_s = scale(X_test, scaler_X)
y_train_s = scale(y_train, scaler_y)
y_test_s = scale(y_test, scaler_y)

# ==========================================================
# 🧠 MODÈLE LSTM
# ==========================================================
tf.keras.backend.clear_session()  # Nettoie les graphes précédents de TensorFlow

# Définition de l’architecture du modèle séquentiel
model = Sequential([
    LSTM(CONFIG["lstm_units"], input_shape=(seq_len, 1)),  # Couche récurrente LSTM
    Dense(CONFIG["dense_units"], activation='tanh'),       # Couche fully connected non linéaire
    Dense(1)                                               # Couche de sortie (valeur scalaire θ_{t+1})
])

# Compilation du modèle : définition de l’optimiseur et de la fonction de perte
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"]),
              loss='mse')  # On minimise l’erreur quadratique moyenne

print(f"\n--- Entraînement du modèle (intégrateur = {integrator.upper()}) ---\n")
print(model.summary())  # Affiche le résumé de l’architecture (nombre de paramètres, couches, etc.)

# Entraînement du modèle sur les données normalisées
history = model.fit(
    X_train_s, y_train_s,
    validation_split=0.1,           # 10% des données d’entraînement servent à la validation
    epochs=CONFIG["epochs"],        # Nombre d’époques d’apprentissage
    batch_size=CONFIG["batch_size"],# Taille des lots
    verbose=1                       # Affiche la progression (barres de chargement)
)

# ==========================================================
# 🔮 PRÉDICTION MULTI-PAS
# ==========================================================
# Simulation de référence pour comparer (vérité physique)
theta0, theta_dot0 = 2.0, 0.0
t_vals, traj_ref = simulate([theta0, theta_dot0], dt=dt, T=10.0, integrator=integrator)
thetas_ref = traj_ref[:, 0]
pred_len = len(t_vals)

# Préparation de la première fenêtre d’entrée pour le LSTM
input_win = thetas_ref[:seq_len].reshape(1, seq_len, 1)
input_win_s = scale(input_win, scaler_X)  # Normalisation de la fenêtre initiale

preds = []  # Liste pour stocker les valeurs prédites successives
for _ in range(pred_len - seq_len):
    # Prédiction du pas suivant (en espace normalisé)
    next_scaled = model.predict(input_win_s, verbose=0)
    # Retour à l’échelle d’origine
    next_val = scaler_y.inverse_transform(next_scaled)[0, 0]
    preds.append(next_val)
    # Mise à jour de la fenêtre d’entrée : on glisse d’un pas, en ajoutant la nouvelle prédiction
    input_win = np.concatenate([input_win.reshape(seq_len, 1)[1:], [[next_val]]]).reshape(1, seq_len, 1)
    input_win_s = scale(input_win, scaler_X)  # Re-normalisation pour le réseau

# Reconstitution de la trajectoire prédite complète (θ simulé + prédictions)
pred_theta = np.concatenate([thetas_ref[:seq_len], np.array(preds)])

# ==========================================================
# 📈 ÉVALUATION ET VISUALISATION
# ==========================================================
ref = thetas_ref[:len(pred_theta)]  # Partie de référence correspondante
# Calcul des métriques d’erreur
rmse = np.sqrt(mean_squared_error(ref, pred_theta))
mae = mean_absolute_error(ref, pred_theta)
print(f"\nRMSE: {rmse:.4f} rad | MAE: {mae:.4f} rad\n")

# Tracé de la trajectoire réelle vs prédite
plt.figure(figsize=(10,5))
plt.plot(t_vals[:len(pred_theta)], ref, label=f'θ réel ({integrator.upper()})', lw=2)
plt.plot(t_vals[:len(pred_theta)], pred_theta, '--', label='θ prédit (LSTM)')
plt.axvline(t_vals[seq_len], color='gray', linestyle=':')  # Ligne verticale indiquant le début des prédictions
plt.xlabel('Temps (s)')
plt.ylabel('θ (rad)')
plt.title(f'Pendule amorti — Simulation ({integrator.upper()}) vs Prédiction LSTM')
plt.legend()
plt.grid(True)
plt.show()

# Tracé de la courbe de perte (entraînement et validation)
plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='Perte (train)')
plt.plot(history.history['val_loss'], label='Perte (val)')
plt.yscale('log')  # Échelle logarithmique pour mieux visualiser la convergence
plt.xlabel('Époque')
plt.ylabel('MSE (log)')
plt.legend()
plt.grid(True)
plt.show()
