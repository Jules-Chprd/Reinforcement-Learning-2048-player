import random
import numpy as np

class Game2048:
    def __init__(self, n=4):
        self.n = n
        self.matrix = self.new_game(n)
        self.matrix = self.add_two(self.matrix)
        self.matrix = self.add_two(self.matrix)

    def new_game(self, n):
        matrix = []
        for i in range(n):
            matrix.append([0] * n)
        return matrix

    def add_two(self, mat):
        empty_cells = []
        for i in range(len(mat)):
            for j in range(len(mat[0])):
                if mat[i][j] == 0:
                    empty_cells.append((i, j))
        if len(empty_cells) == 0:
            return mat
        
        index_pair = empty_cells[random.randint(0, len(empty_cells) - 1)]
        
        if random.random() >= 0.9:
            mat[index_pair[0]][index_pair[1]] = 4
        else:
            mat[index_pair[0]][index_pair[1]] = 2
        return mat

    def reverse(self, mat):
        new = []
        for i in range(len(mat)):
            new.append([])
            for j in range(len(mat[0])):
                new[i].append(mat[i][len(mat[0]) - j - 1])
        return new

    def transpose(self, mat):
        return [list(row) for row in zip(*mat)]

    def cover_up(self, mat):
        new = [[0, 0, 0, 0] for _ in range(4)]
        done = False
        for i in range(4):
            count = 0
            for j in range(4):
                if mat[i][j] != 0:
                    new[i][count] = mat[i][j]
                    if j != count:
                        done = True
                    count += 1
        return new, done

    def merge(self, mat):
        done = False
        score = 0
        for i in range(4):
            for j in range(3):
                if mat[i][j] == mat[i][j+1] and mat[i][j] != 0:
                    mat[i][j] *= 2
                    score += mat[i][j]
                    mat[i][j+1] = 0
                    done = True
        return mat, done, score

    def up(self, game):
        game = self.transpose(game)
        game, done = self.cover_up(game)
        game, done2, score = self.merge(game)
        game, done3 = self.cover_up(game)
        game = self.transpose(game)
        return game, done or done2 or done3, score

    def down(self, game):
        game = self.transpose(game)
        game = self.reverse(game)
        game, done = self.cover_up(game)
        game, done2, score = self.merge(game)
        game, done3 = self.cover_up(game)
        game = self.reverse(game)
        game = self.transpose(game)
        return game, done or done2 or done3, score

    def left(self, game):
        game, done = self.cover_up(game)
        game, done2, score = self.merge(game)
        game, done3 = self.cover_up(game)
        return game, done or done2 or done3, score

    def right(self, game):
        game = self.reverse(game)
        game, done = self.cover_up(game)
        game, done2, score = self.merge(game)
        game, done3 = self.cover_up(game)
        game = self.reverse(game)
        return game, done or done2 or done3, score

    def get_state(self):
        return np.array(self.matrix)

    def step(self, action):
        # 0: Up, 1: Left, 2: Right, 3: Down
        prev_matrix = [row[:] for row in self.matrix]
        
        if action == 0:
            self.matrix, changed, score = self.up(self.matrix)
        elif action == 1:
            self.matrix, changed, score = self.left(self.matrix)
        elif action == 2:
            self.matrix, changed, score = self.right(self.matrix)
        elif action == 3:
            self.matrix, changed, score = self.down(self.matrix)
        else:
            changed = False
            score = 0

        # Game Logic: Add new tile if move valid
        if changed:
            self.matrix = self.add_two(self.matrix)
            
        # Check Game Over
        done = False
        if not changed:
            # Check if any move is possible
            if not self.moves_available():
                done = True
        
        # Custom Reward (inspiré du Git): Score + Bonus pour tuile max
        reward = score
        if changed:
             reward += 1 # Petite récompense pour un coup valide
        else:
             reward = -10 # Pénalité pour coup invalide

        return np.array(self.matrix), reward, done

    def moves_available(self):
        # Check if moves are possible
        for i in range(4):
            for j in range(4):
                if self.matrix[i][j] == 0: return True
                if i < 3 and self.matrix[i][j] == self.matrix[i+1][j]: return True
                if j < 3 and self.matrix[i][j] == self.matrix[i][j+1]: return True
        return False
    
    def reset(self):
        self.matrix = self.new_game(self.n)
        self.matrix = self.add_two(self.matrix)
        self.matrix = self.add_two(self.matrix)
        return np.array(self.matrix)