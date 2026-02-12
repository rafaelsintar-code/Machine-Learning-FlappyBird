import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import os

class DQNetwork(nn.Module):
    """Red Neuronal para Deep Q-Learning"""
    def __init__(self, state_size, action_size):
        super(DQNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, action_size)
        
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = torch.relu(self.fc3(x))
        return self.fc4(x)

class DQNAgent:
    def __init__(self, state_size=8, action_size=2):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hiperparámetros
        self.memory = deque(maxlen=50000)
        self.gamma = 0.95           # Factor de descuento
        self.epsilon = 1.0          # Exploración inicial
        self.epsilon_min = 0.01     # Exploración mínima
        self.epsilon_decay = 0.9995 # Decaimiento de exploración
        self.learning_rate = 0.0005
        self.batch_size = 64
        self.update_target_every = 5  # Actualizar red objetivo cada X episodios
        
        # GPU si está disponible
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Usando dispositivo: {self.device}")
        
        # Redes neuronales
        self.model = DQNetwork(state_size, action_size).to(self.device)
        self.target_model = DQNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()
        
        self.update_target_model()
        
        # Estadísticas
        self.training_step = 0
        
    def update_target_model(self):
        """Copiar pesos de la red principal a la red objetivo"""
        self.target_model.load_state_dict(self.model.state_dict())
    
    def remember(self, state, action, reward, next_state, done):
        """Guardar experiencia en memoria de repetición"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state, training=True):
        """
        Elegir acción usando política epsilon-greedy
        0 = No hacer nada
        1 = Saltar
        """
        if training and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
        return q_values.argmax().item()
    
    def replay(self):
        """Entrenar la red con experiencias pasadas"""
        if len(self.memory) < self.batch_size:
            return None
        
        # Muestreo aleatorio de experiencias
        minibatch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([t[0] for t in minibatch])).to(self.device)
        actions = torch.LongTensor([t[1] for t in minibatch]).to(self.device)
        rewards = torch.FloatTensor([t[2] for t in minibatch]).to(self.device)
        next_states = torch.FloatTensor(np.array([t[3] for t in minibatch])).to(self.device)
        dones = torch.FloatTensor([t[4] for t in minibatch]).to(self.device)
        
        # Q-values actuales
        current_q = self.model(states).gather(1, actions.unsqueeze(1))
        
        # Q-values objetivo (usando red objetivo)
        with torch.no_grad():
            max_next_q = self.target_model(next_states).max(1)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q
        
        # Calcular pérdida
        loss = self.criterion(current_q.squeeze(), target_q)
        
        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        # Clip gradientes para estabilidad
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        # Decaer epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        self.training_step += 1
        
        return loss.item()
    
    def save(self, filename):
        """Guardar modelo entrenado"""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'target_model_state_dict': self.target_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step
        }, filename)
        print(f"✅ Modelo guardado: {filename}")
    
    def load(self, filename):
        """Cargar modelo entrenado"""
        if not os.path.exists(filename):
            print(f"⚠️  Archivo no encontrado: {filename}")
            return False
        
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.target_model.load_state_dict(checkpoint['target_model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_min)
        self.training_step = checkpoint.get('training_step', 0)
        
        print(f"✅ Modelo cargado: {filename}")
        print(f"   Epsilon: {self.epsilon:.4f}")
        print(f"   Pasos de entrenamiento: {self.training_step}")
        return True
    
    def get_stats(self):
        """Obtener estadísticas del agente"""
        return {
            'epsilon': self.epsilon,
            'memory_size': len(self.memory),
            'training_step': self.training_step
        }