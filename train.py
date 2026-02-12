from flappy_game import FlappyBirdGame
from dqn_agent import DQNAgent
import matplotlib.pyplot as plt
import numpy as np
import os
import time

def plot_training_progress(scores, avg_scores, epsilons, losses, episode):
    """Graficar progreso del entrenamiento"""
    plt.figure(figsize=(20, 5))
    
    # Scores
    plt.subplot(1, 4, 1)
    plt.plot(scores, alpha=0.6, label='Score', color='blue')
    plt.plot(avg_scores, label='Promedio (100 ep)', linewidth=2, color='red')
    plt.xlabel('Episodio')
    plt.ylabel('Score')
    plt.title('Progreso del Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Epsilon
    plt.subplot(1, 4, 2)
    plt.plot(epsilons, color='green')
    plt.xlabel('Episodio')
    plt.ylabel('Epsilon')
    plt.title('Exploración vs Explotación')
    plt.grid(True, alpha=0.3)
    
    # Pérdida
    plt.subplot(1, 4, 3)
    if losses:
        plt.plot(losses, alpha=0.7, color='orange')
        plt.xlabel('Episodio')
        plt.ylabel('Loss')
        plt.title('Pérdida del Entrenamiento')
        plt.grid(True, alpha=0.3)
    
    # Histograma de scores
    plt.subplot(1, 4, 4)
    plt.hist(scores, bins=20, edgecolor='black', color='purple', alpha=0.7)
    plt.xlabel('Score')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de Scores')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'models/training_progress_ep{episode}.png', dpi=150)
    plt.close()

def train():
    # Configuración
    EPISODES = 1000
    MAX_STEPS = 10000
    RENDER_EVERY = 50  # Renderizar cada X episodios
    SAVE_EVERY = 50    # Guardar modelo cada X episodios
    
    # Crear directorios
    os.makedirs('models', exist_ok=True)
    
    print("=" * 60)
    print("  ENTRENAMIENTO DE FLAPPY BIRD CON DEEP Q-LEARNING")
    print("=" * 60)
    print()
    
    # Inicializar
    agent = DQNAgent(state_size=8, action_size=2)
    
    # CREAR UNA SOLA INSTANCIA DEL JUEGO
    game = FlappyBirdGame(render=True)  # Siempre renderizar
    
    # Métricas
    scores = []
    avg_scores = []
    epsilons = []
    losses = []
    best_score = 0
    
    # Preguntar si cargar modelo existente
    if os.path.exists('models/flappybird_latest.pth'):
        response = input("¿Cargar modelo existente? (s/n): ")
        if response.lower() == 's':
            agent.load('models/flappybird_latest.pth')
    
    print()
    print("🎮 Iniciando entrenamiento...")
    print("📊 Presiona Ctrl+C para detener en cualquier momento")
    print()
    
    start_time = time.time()
    
    try:
        for episode in range(EPISODES):
            # REUTILIZAR LA MISMA VENTANA, SOLO RESETEAR
            state = game.reset()
            episode_reward = 0
            episode_loss = []
            steps = 0
            
            episode_start = time.time()
            
            for step in range(MAX_STEPS):
                # Agente decide acción
                action = agent.act(state, training=True)
                
                # Ejecutar acción
                next_state, reward, done = game.step(action)
                
                if next_state is None:  # Usuario cerró la ventana
                    raise KeyboardInterrupt
                
                episode_reward += reward
                
                # Guardar experiencia
                agent.remember(state, action, reward, next_state, done)
                
                # Entrenar
                if len(agent.memory) >= agent.batch_size:
                    loss = agent.replay()
                    if loss is not None:
                        episode_loss.append(loss)
                
                state = next_state
                steps += 1
                
                if done:
                    break
            
            # NO CERRAR EL JUEGO, solo continuar
            
            # Guardar score
            score = game.score
            
            # Actualizar red objetivo periódicamente
            if episode % agent.update_target_every == 0 and episode > 0:
                agent.update_target_model()
            
            # Guardar métricas
            scores.append(score)
            avg_score = np.mean(scores[-100:])
            avg_scores.append(avg_score)
            epsilons.append(agent.epsilon)
            
            avg_loss = np.mean(episode_loss) if episode_loss else 0
            losses.append(avg_loss)
            
            # Mejor score
            if score > best_score:
                best_score = score
                agent.save('models/flappybird_best.pth')
            
            # Tiempo del episodio
            episode_time = time.time() - episode_start
            
            # Mostrar progreso
            print(f"Episodio {episode + 1}/{EPISODES}")
            print(f"  Score: {score:3d} | Best: {best_score:3d} | Avg(100): {avg_score:6.2f}")
            print(f"  Steps: {steps:4d} | Reward: {episode_reward:7.2f}")
            print(f"  Epsilon: {agent.epsilon:.4f} | Loss: {avg_loss:.4f}")
            print(f"  Tiempo: {episode_time:.2f}s | Memoria: {len(agent.memory)}")
            print("-" * 60)
            
            # Guardar modelo periódicamente
            if (episode + 1) % SAVE_EVERY == 0:
                agent.save(f'models/flappybird_ep{episode + 1}.pth')
                agent.save('models/flappybird_latest.pth')
                plot_training_progress(scores, avg_scores, epsilons, losses, episode + 1)
                
                elapsed = time.time() - start_time
                print(f"\n⏱️  Tiempo transcurrido: {elapsed/60:.1f} minutos")
                print(f"📊 Gráfica guardada: models/training_progress_ep{episode + 1}.png\n")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Entrenamiento interrumpido por el usuario")
    
    finally:
        # Guardar modelo final
        agent.save('models/flappybird_final.pth')
        agent.save('models/flappybird_latest.pth')
        plot_training_progress(scores, avg_scores, epsilons, losses, len(scores))
        
        total_time = time.time() - start_time
        
        print("\n" + "=" * 60)
        print("  RESUMEN DEL ENTRENAMIENTO")
        print("=" * 60)
        print(f"📊 Episodios completados: {len(scores)}")
        print(f"🏆 Mejor score: {best_score}")
        print(f"📈 Promedio últimos 100: {avg_scores[-1]:.2f}")
        print(f"⏱️  Tiempo total: {total_time/60:.1f} minutos")
        print(f"💾 Modelos guardados en: ./models/")
        print("=" * 60)

if __name__ == "__main__":
    train()