import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import math
import time
from game_2048 import Game2048

# --- Configuration (Expérience 2 : Improved) ---
BATCH_SIZE = 128
LR = 0.0005
GAMMA = 0.90
EPSILON_START = 0.9
EPSILON_END = 0.05
# Decay en "steps" : 200 000 steps ≈ 2000 parties d'exploration
EPSILON_DECAY = 200000 
MEMORY_SIZE = 10000
TARGET_UPDATE = 10
NUM_EPISODES = 5000 # On vise loin !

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

# --- 1. Prétraitement (One-Hot Encoding) ---
def preprocess_state(board):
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

# --- 2. Architecture DQN Améliorée (Gros Cerveau) ---
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        # Plus de filtres : 128 et 256 (au lieu de 64/128)
        self.conv1 = nn.Conv2d(16, 128, kernel_size=(2,2)) 
        self.conv2 = nn.Conv2d(128, 256, kernel_size=(2,2))
        
        # Couche dense plus large : 512 neurones (au lieu de 256)
        self.fc1 = nn.Linear(256 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# --- 3. Mémoire ---
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# --- Initialisation ---
policy_net = DQN().to(device)
target_net = DQN().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayMemory(MEMORY_SIZE)

scores = []
losses = []
max_tiles = []

# --- 4. Boucle d'entraînement ---
steps_done = 0
start_time = time.time()
print(f"Démarrage de l'entraînement pour {NUM_EPISODES} épisodes...")

try:
    for episode in range(NUM_EPISODES):
        game = Game2048()
        state = preprocess_state(game.matrix)
        total_score = 0
        total_loss = 0
        loss_count = 0
        
        while True:
            epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
                      math.exp(-1. * steps_done / EPSILON_DECAY)
            steps_done += 1
            
            # Action
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    action = policy_net(state).max(1)[1].item()

            # Environnement
            next_matrix, reward, done = game.step(action)
            next_state = preprocess_state(next_matrix)
            total_score += reward

            # Mémoire
            memory.push(state, action, reward, next_state, done)
            state = next_state

            # Apprentissage
            if len(memory) > BATCH_SIZE:
                transitions = memory.sample(BATCH_SIZE)
                batch_state, batch_action, batch_reward, batch_next_state, batch_done = zip(*transitions)

                batch_state = torch.cat(batch_state)
                batch_action = torch.tensor(batch_action).unsqueeze(1).to(device)
                batch_reward = torch.tensor(batch_reward).to(device)
                batch_next_state = torch.cat(batch_next_state)
                batch_done = torch.tensor(batch_done, dtype=torch.float32).to(device)

                current_q = policy_net(batch_state).gather(1, batch_action).squeeze(1)
                next_q = target_net(batch_next_state).max(1)[0]
                expected_q = batch_reward + (GAMMA * next_q * (1 - batch_done))

                loss = nn.SmoothL1Loss()(current_q, expected_q)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                loss_count += 1

            if done:
                break

        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # Logs
        avg_loss = total_loss / loss_count if loss_count > 0 else 0
        scores.append(total_score)
        losses.append(avg_loss)
        max_tiles.append(np.max(game.matrix))
        
        if episode % 50 == 0:
            print(f"Ep {episode}/{NUM_EPISODES} | Score: {total_score} | Max: {np.max(game.matrix)} | Eps: {epsilon:.2f} | Loss: {avg_loss:.4f}")

except KeyboardInterrupt:
    print("\nArrêt manuel ! Sauvegarde des graphiques en cours...")

# --- 5. Sauvegarde des Graphiques (Noms _Improved) ---
print("Génération des images...")

plt.figure(figsize=(12, 4))
plt.plot(scores)
plt.title("Score (Expérience 2 - Improved)")
plt.savefig("Score_Curve_Improved.png")

plt.figure(figsize=(12, 4))
plt.plot(losses)
plt.title("Loss (Expérience 2 - Improved)")
plt.savefig("Loss_Curve_Improved.png")

plt.figure(figsize=(12, 4))
plt.plot(max_tiles)
plt.title("Max Tile (Expérience 2 - Improved)")
plt.savefig("MaxTile_Curve_Improved.png")

duration = time.time() - start_time
print(f"Terminé en {duration/60:.1f} minutes ! Images sauvegardées.")