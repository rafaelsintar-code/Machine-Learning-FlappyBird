from flappy_game import FlappyBirdGame
from dqn_agent import DQNAgent
import time
import os
import pygame
def play_game(model_path='models/flappybird_best.pth', episodes=10):
    """Ver al agente entrenado jugar"""
    
    print("=" * 60)
    print("  FLAPPY BIRD AI - MODO DEMO")
    print("=" * 60)
    print()
    
    # Cargar agente
    agent = DQNAgent(state_size=8, action_size=2)
    
    if not os.path.exists(model_path):
        print(f"⚠️  Modelo no encontrado: {model_path}")
        print("\nModelos disponibles:")
        if os.path.exists('models'):
            models = [f for f in os.listdir('models') if f.endswith('.pth')]
            if models:
                for i, model in enumerate(models, 1):
                    print(f"  {i}. {model}")
                print()
                choice = input("Selecciona un modelo (número) o Enter para cancelar: ")
                if choice.isdigit() and 1 <= int(choice) <= len(models):
                    model_path = f"models/{models[int(choice) - 1]}"
                else:
                    print("Cancelado.")
                    return
            else:
                print("  No hay modelos disponibles.")
                print("\n💡 Entrena primero con: python train.py")
                return
        else:
            print("  Carpeta 'models' no existe.")
            print("\n💡 Entrena primero con: python train.py")
            return
    
    agent.load(model_path)
    agent.epsilon = 0  # Sin exploración, solo explotación
    
    print()
    print("🎮 Iniciando demo...")
    print("🎯 El agente jugará en modo experto (sin exploración)")
    print("❌ Cierra la ventana o presiona Ctrl+C para salir")
    print()
    
    scores_list = []
    
    try:
        for ep in range(episodes):
            game = FlappyBirdGame(render=True)
            state = game.reset()
            steps = 0
            
            print(f"\n{'='*40}")
            print(f"  Episodio {ep + 1}/{episodes}")
            print(f"{'='*40}")
            
            while True:
                # Agente decide (sin exploración)
                action = agent.act(state, training=False)
                
                # Ejecutar acción
                next_state, reward, done = game.step(action)
                
                if next_state is None:  # Usuario cerró ventana
                    game.close()
                    raise KeyboardInterrupt
                
                state = next_state
                steps += 1
                
                if done:
                    break
            
            score = game.score
            scores_list.append(score)
            
            print(f"\n✅ Episodio completado")
            print(f"   Score: {score}")
            print(f"   Steps: {steps}")
            
            game.close()
            
            # Pausa entre episodios
            if ep < episodes - 1:
                print("\n⏳ Siguiente episodio en 2 segundos...")
                time.sleep(2)
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo detenida por el usuario")
    
    finally:
        if scores_list:
            print("\n" + "=" * 60)
            print("  ESTADÍSTICAS DE LA DEMO")
            print("=" * 60)
            print(f"🎮 Episodios jugados: {len(scores_list)}")
            print(f"🏆 Mejor score: {max(scores_list)}")
            print(f"📊 Score promedio: {sum(scores_list) / len(scores_list):.2f}")
            print(f"📉 Peor score: {min(scores_list)}")
            print("=" * 60)

def play_human():
    """Modo de juego humano"""
    print("=" * 60)
    print("  FLAPPY BIRD - MODO HUMANO")
    print("=" * 60)
    print()
    print("🎮 Controles:")
    print("   ESPACIO = Saltar")
    print("   ESC = Salir")
    print()
    print("Iniciando juego...")
    print()
    
    
    
    game = FlappyBirdGame(render=True)
    running = True
    
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        game.bird.jump()
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            _, _, done = game.step(0)
            
            if done:
                print(f"\n💀 Game Over! Score: {game.score}")
                print("Reiniciando en 2 segundos...")
                time.sleep(2)
                game.reset()
    
    except KeyboardInterrupt:
        print("\n\nSaliendo...")
    
    finally:
        game.close()

if __name__ == "__main__":
    import sys
    
    print()
    print("Selecciona modo:")
    print("  1. Ver al agente jugar (AI)")
    print("  2. Jugar tú mismo (Humano)")
    print()
    
    choice = input("Opción (1 o 2): ").strip()
    
    if choice == "1":
        # Modo AI
        model_choice = input("\n¿Qué modelo usar? (best/latest/final o ruta): ").strip()
        if not model_choice:
            model_choice = "best"
        
        if not model_choice.endswith('.pth'):
            model_path = f"models/flappybird_{model_choice}.pth"
        else:
            model_path = model_choice
        
        num_episodes = input("¿Cuántos episodios? (default: 10): ").strip()
        num_episodes = int(num_episodes) if num_episodes.isdigit() else 10
        
        play_game(model_path, num_episodes)
    
    elif choice == "2":
        # Modo humano
        play_human()
    
    else:
        print("Opción inválida.")