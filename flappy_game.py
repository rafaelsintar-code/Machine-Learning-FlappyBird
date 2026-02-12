import pygame
import random
import numpy as np

# Inicializar Pygame
pygame.init()

# Constantes
SCREEN_WIDTH = 400
SCREEN_HEIGHT = 600
FPS = 60

# Colores
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (135, 206, 250)
GREEN = (34, 139, 34)
YELLOW = (255, 223, 0)
RED = (255, 0, 0)

class Bird:
    def __init__(self):
        self.x = 80
        self.y = SCREEN_HEIGHT // 2
        self.velocity = 0
        self.gravity = 0.35  # Ajustado: cae más lento
        self.jump_strength = -7.5  # Ajustado: salto suave
        self.size = 30
        self.alive = True
        
    def jump(self):
        if self.alive:
            self.velocity = self.jump_strength
    
    def update(self):
        if self.alive:
            self.velocity += self.gravity
            self.y += self.velocity
            
            # Colisión con bordes
            if self.y <= 0 or self.y >= SCREEN_HEIGHT - self.size:
                self.alive = False
    
    def draw(self, screen):
        pygame.draw.circle(screen, YELLOW, (int(self.x), int(self.y)), self.size // 2)
        # Ojo
        pygame.draw.circle(screen, BLACK, (int(self.x + 5), int(self.y - 5)), 3)

class Pipe:
    def __init__(self, x):
        self.x = x
        self.width = 70
        self.gap = 180  # Ajustado: más espacio entre tuberías (era 150)
        self.gap_y = random.randint(150, SCREEN_HEIGHT - 150 - self.gap)
        self.speed = 3
        self.passed = False
        
    def update(self):
        self.x -= self.speed
    
    def draw(self, screen):
        # Tubo superior
        pygame.draw.rect(screen, GREEN, 
                        (self.x, 0, self.width, self.gap_y))
        pygame.draw.rect(screen, BLACK, 
                        (self.x, 0, self.width, self.gap_y), 3)
        
        # Tubo inferior
        pygame.draw.rect(screen, GREEN, 
                        (self.x, self.gap_y + self.gap, 
                         self.width, SCREEN_HEIGHT - self.gap_y - self.gap))
        pygame.draw.rect(screen, BLACK, 
                        (self.x, self.gap_y + self.gap, 
                         self.width, SCREEN_HEIGHT - self.gap_y - self.gap), 3)
    
    def collides_with(self, bird):
        bird_rect = pygame.Rect(bird.x - bird.size // 2, 
                               bird.y - bird.size // 2, 
                               bird.size, bird.size)
        
        # Tubo superior
        upper_pipe = pygame.Rect(self.x, 0, self.width, self.gap_y)
        # Tubo inferior
        lower_pipe = pygame.Rect(self.x, self.gap_y + self.gap, 
                                self.width, SCREEN_HEIGHT - self.gap_y - self.gap)
        
        return bird_rect.colliderect(upper_pipe) or bird_rect.colliderect(lower_pipe)
    
    def is_off_screen(self):
        return self.x + self.width < 0

class FlappyBirdGame:
    def __init__(self, render=True):
        self.render_game = render
        self.screen = None
        self.clock = None
        self.font = None
        
        if self.render_game:
            # Reinicializar pygame si es necesario
            if not pygame.get_init():
                pygame.init()
            
            # Forzar tamaño específico de ventana
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
            pygame.display.set_caption("Flappy Bird AI")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 36)
        
        self.reset()
    
    def reset(self):
        """Reiniciar el juego"""
        self.bird = Bird()
        self.pipes = [Pipe(SCREEN_WIDTH + 200)]
        self.score = 0
        self.frame_count = 0
        return self.get_state()
    
    def get_state(self):
        """
        Obtener estado del juego para el agente
        Retorna: array numpy de 8 características
        """
        # Encontrar el tubo más cercano
        next_pipe = None
        for pipe in self.pipes:
            if pipe.x + pipe.width > self.bird.x:
                next_pipe = pipe
                break
        
        if next_pipe is None:
            next_pipe = self.pipes[-1]
        
        # Estado normalizado
        state = np.array([
            self.bird.y / SCREEN_HEIGHT,                          # Altura del pájaro
            self.bird.velocity / 10,                              # Velocidad del pájaro
            (next_pipe.x - self.bird.x) / SCREEN_WIDTH,          # Distancia horizontal al tubo
            next_pipe.gap_y / SCREEN_HEIGHT,                     # Altura del hueco superior
            (next_pipe.gap_y + next_pipe.gap) / SCREEN_HEIGHT,  # Altura del hueco inferior
            (next_pipe.gap_y + next_pipe.gap / 2 - self.bird.y) / SCREEN_HEIGHT,  # Distancia vertical al centro
            (next_pipe.gap_y - self.bird.y) / SCREEN_HEIGHT,    # Distancia al borde superior
            ((next_pipe.gap_y + next_pipe.gap) - self.bird.y) / SCREEN_HEIGHT  # Distancia al borde inferior
        ], dtype=np.float32)
        
        return state
    
    def step(self, action):
        """
        Ejecutar una acción
        action: 0 = no hacer nada, 1 = saltar
        Retorna: (estado, recompensa, done)
        """
        self.frame_count += 1
        
        # Procesar eventos (necesario para Pygame)
        if self.render_game:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return None, 0, True
        
        # Acción del agente
        if action == 1:
            self.bird.jump()
        
        # Actualizar pájaro
        self.bird.update()
        
        # Actualizar tubos
        for pipe in self.pipes:
            pipe.update()
            
            # Colisión
            if pipe.collides_with(self.bird):
                self.bird.alive = False
            
            # Scoring
            if not pipe.passed and pipe.x + pipe.width < self.bird.x:
                pipe.passed = True
                self.score += 1
        
        # Remover tubos fuera de pantalla
        self.pipes = [p for p in self.pipes if not p.is_off_screen()]
        
        # Agregar nuevos tubos
        if len(self.pipes) < 3 and self.pipes[-1].x < SCREEN_WIDTH - 300:
            self.pipes.append(Pipe(SCREEN_WIDTH + 100))
        
        # Calcular recompensa
        reward = self.calculate_reward()
        
        # Verificar si terminó
        done = not self.bird.alive
        
        # Renderizar
        if self.render_game:
            self.render()
        
        return self.get_state(), reward, done
    
    def calculate_reward(self):
        """Calcular recompensa para el agente"""
        if not self.bird.alive:
            return -100  # Penalización por morir
        
        reward = 1  # Recompensa por estar vivo
        
        # Bonus por pasar un tubo
        if self.frame_count % 10 == 0:
            reward += 0.1
        
        # Penalización por estar muy arriba o muy abajo
        if self.bird.y < 50 or self.bird.y > SCREEN_HEIGHT - 50:
            reward -= 0.5
        
        # Bonus por mantener altura media
        center = SCREEN_HEIGHT / 2
        distance_from_center = abs(self.bird.y - center)
        if distance_from_center < 100:
            reward += 0.2
        
        return reward
    
    def render(self):
        """Dibujar el juego"""
        # Fondo
        self.screen.fill(BLUE)
        
        # Dibujar tubos
        for pipe in self.pipes:
            pipe.draw(self.screen)
        
        # Dibujar pájaro
        self.bird.draw(self.screen)
        
        # Mostrar puntuación
        score_text = self.font.render(f"Score: {self.score}", True, BLACK)
        self.screen.blit(score_text, (10, 10))
        
        # Mostrar FPS
        fps_text = self.font.render(f"FPS: {int(self.clock.get_fps())}", True, BLACK)
        self.screen.blit(fps_text, (10, 50))
        
        pygame.display.flip()
        self.clock.tick(FPS)
    
    def close(self):
        """Cerrar el juego"""
        # NO cerrar pygame completamente, solo la ventana si existe
        if self.render_game and self.screen:
            # Limpiar pantalla
            pass
        # NO llamar pygame.quit() aquí

# Prueba rápida del juego
if __name__ == "__main__":
    game = FlappyBirdGame(render=True)
    running = True
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    game.bird.jump()
        
        _, _, done = game.step(0)
        
        if done:
            print(f"Game Over! Score: {game.score}")
            game.reset()
    
    game.close()