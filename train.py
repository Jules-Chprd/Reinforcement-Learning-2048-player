import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from game_2048 import Game2048
import matplotlib.pyplot as plt
import math

# --- Hyperparamètres ---
BATCH_SIZE = 128
LR = 0.0005
GAMMA = 0.90
EPSILON_START = 0.9
EPSILON_END = 0.05
EPSILON_DECAY = 1000
MEMORY_SIZE = 10000
TARGET_UPDATE = 10
NUM_EPISODES = 1000 

# --- Détection Automatique de l'Accélération (Mac MPS / Nvidia CUDA) ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("🚀 Accélération Mac (MPS) activée ! L'entraînement sera rapide.")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("🚀 Accélération NVIDIA (CUDA) activée !")
else:
    device = torch.device("cpu")
    print("⚠️ Pas d'accélération détectée (CPU). Cela risque d'être lent.")

#  1. Préparation des données (One-Hot Encoding) 
def preprocess_state(board):
    # Transforme une grille 4x4 en tenseur 4x4x16 (puissances de 2)
    # log2(2048) = 11, on prend 16 couches pour être large (jusqu'à 65536)
    board = np.array(board)
    board[board == 0] = 1 
    board = np.log2(board).astype(int)
    
    layer_count = 16
    state = np.zeros((layer_count, 4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            val = board[i][j]
            if val < layer_count:
                state[val][i][j] = 1.0
    return torch.tensor(state).unsqueeze(0).to(device)

# --- 2. Architecture DQN (CNN) ---
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        # Entrée: 16 canaux (one-hot), Sortie 4 actions
        self.conv1 = nn.Conv2d(16, 64, kernel_size=(2,2)) # Détecte paires locales
        self.conv2 = nn.Conv2d(64, 128, kernel_size=(2,2))
        
        self.fc1 = nn.Linear(128 * 2 * 2, 256)
        self.fc2 = nn.Linear(256, 4) # 4 Actions
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1) # Flatten
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# --- 3. Replay Memory ---
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# --- 4. Initialisation ---
policy_net = DQN().to(device)
target_net = DQN().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayMemory(MEMORY_SIZE)

# Listes pour les graphiques
episode_scores = []
episode_losses = []
episode_max_tiles = []

# --- 5. Boucle d'entraînement ---
steps_done = 0

print(f"Démarrage de l'entraînement sur {device} pour {NUM_EPISODES} épisodes...")

try:
    for episode in range(NUM_EPISODES):
        game = Game2048()
        state = preprocess_state(game.matrix)
        total_score = 0
        total_loss = 0
        loss_count = 0
        
        while True:
            # Epsilon-Greedy
            epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
                      math.exp(-1. * steps_done / EPSILON_DECAY)
            steps_done += 1
            
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    action = policy_net(state).max(1)[1].item()

            # Jouer le coup
            next_matrix, reward, done = game.step(action)
            next_state = preprocess_state(next_matrix)
            total_score += reward

            # Stocker
            memory.push(state, action, reward, next_state, done)
            state = next_state

            # Apprendre (Optimisation)
            if len(memory) > BATCH_SIZE:
                transitions = memory.sample(BATCH_SIZE)
                batch_state, batch_action, batch_reward, batch_next_state, batch_done = zip(*transitions)

                batch_state = torch.cat(batch_state)
                batch_action = torch.tensor(batch_action).unsqueeze(1).to(device)
                batch_reward = torch.tensor(batch_reward).to(device)
                batch_next_state = torch.cat(batch_next_state)
                batch_done = torch.tensor(batch_done, dtype=torch.float32).to(device)

                # Q(s, a)
                current_q = policy_net(batch_state).gather(1, batch_action).squeeze(1)
                
                # Max Q(s', a')
                next_q = target_net(batch_next_state).max(1)[0]
                expected_q = batch_reward + (GAMMA * next_q * (1 - batch_done))

                # Loss (Huber loss est souvent mieux pour DQN que MSE)
                loss = nn.SmoothL1Loss()(current_q, expected_q)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                loss_count += 1

            if done:
                break

        # Mise à jour du réseau cible
        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # Logging
        avg_loss = total_loss / loss_count if loss_count > 0 else 0
        episode_scores.append(total_score)
        episode_losses.append(avg_loss)
        episode_max_tiles.append(np.max(game.matrix))
        
        if episode % 10 == 0:
            print(f"Episode {episode}/{NUM_EPISODES} | Score: {total_score} | Max Tile: {np.max(game.matrix)} | Epsilon: {epsilon:.2f} | Loss: {avg_loss:.4f}")

except KeyboardInterrupt:
    print("\n⚠️ Arrêt manuel ! Sauvegarde des graphiques en cours...")

# --- 6. Sauvegarde et Graphiques (Pour le rapport) ---
print("Entraînement terminé.")

# Graphique des Scores
plt.figure(figsize=(10,5))
plt.plot(episode_scores)
plt.title("Score par Épisode")
plt.xlabel("Épisode")
plt.ylabel("Score")
plt.savefig("Score_Curve.png")
print("Image Score_Curve.png sauvegardée.")

# Graphique des Pertes (Loss)
plt.figure(figsize=(10,5))
plt.plot(episode_losses)
plt.title("Perte (Loss) moyenne par Épisode")
plt.xlabel("Épisode")
plt.ylabel("Loss")
plt.savefig("Loss_Curve.png")
print("Image Loss_Curve.png sauvegardée.")

# Graphique de la Tuile Maximale
plt.figure(figsize=(10,5))
plt.plot(episode_max_tiles)
plt.title("Tuile Maximale par Épisode")
plt.xlabel("Épisode")
plt.ylabel("Tuile Maximale")
plt.savefig("MaxTile_Curve.png")
print("Image MaxTile_Curve.png sauvegardée.")