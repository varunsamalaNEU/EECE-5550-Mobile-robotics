import numpy as np
from heapq import heappush, heappop
from sys import float_info
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import math
import random
from random import randint

EPS = float_info.epsilon

class GridMap:
    def __init__(self):
        self.width = 0
        self.height = 0
        self.cells = []
        
    def ReadFromString(self, map_string, width, height):
        '''
        Converting a string with # and . to a grid map
        '''
        self.width = width
        self.height = height
        self.cells = np.zeros((height, width), dtype=int)
        
        lines = map_string.strip().split('\n')
        for i, line in enumerate(lines):
            if i >= height:
                break
            line = line.strip()
            for j, char in enumerate(line.split()):
                if j >= width:
                    break
                if char == '#':
                    self.cells[i, j] = 1
                elif char == '.':
                    self.cells[i, j] = 0
    
    def SetGridCells(self, width, height, gridCells):
        '''
        Initialization of map by list of cells.
        '''
        self.width = width
        self.height = height
        self.cells = gridCells
    
    def inBounds(self, i, j):
        """Check if coordinates are within grid bounds"""
        return 0 <= i < self.height and 0 <= j < self.width
        
    def Traversable(self, i, j):
        """Check if cell is traversable (not an obstacle)"""
        return self.inBounds(i, j) and self.cells[i, j] == 0
    
    def GetNeighbors(self, i, j):
        """
        Returns 4-connected neighbors of cell (i, j) that are traversable
        """
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right
        neighbors = []
        
        for di, dj in directions:
            ni, nj = i + di, j + dj
            if self.Traversable(ni, nj):
                neighbors.append((ni, nj))
        
        return neighbors


class Node:
    def __init__(self, position, g=0, h=0, F=None, parent=None):
        if isinstance(position, (tuple, list)):
            self.i = position[0]  # row
            self.j = position[1]  # column
            self.position = position
        else:
            raise ValueError("Position must be a tuple or list of (i, j)")
            
        self.g = g  # Cost from start
        self.h = h  # Heuristic cost to goal
        if F is None:
            self.F = g + h  # Total cost
        else:
            self.F = F
        self.parent = parent
    
    def __eq__(self, other):
        return (self.i == other.i) and (self.j == other.j)
    
    def __lt__(self, other):
        return self.F < other.F or (abs(self.F - other.F) < EPS and (self.g > other.g))
    
    def __hash__(self):
        return hash((self.i, self.j))


class OpenSet:
    '''
    OpenSet class represents the OPEN list of nodes to be explored
    '''
    
    def __init__(self):
        self.heap = []
        self.lookup = {}
        self.counter = 0
    
    def add(self, node):
        key = (node.i, node.j)
        if key in self.lookup:
            existing_node = self.lookup[key]
            if node.g < existing_node.g:
                # Update existing node
                existing_node.i = existing_node.j = -1  # Invalidate old
                self.counter += 1
                heappush(self.heap, (node.F, self.counter, node))
                self.lookup[key] = node
        else:
            self.counter += 1
            heappush(self.heap, (node.F, self.counter, node))
            self.lookup[key] = node
    
    def pop(self):
        while self.heap:
            _, _, node = heappop(self.heap)
            key = (node.i, node.j)
            if key in self.lookup and self.lookup[key] == node:
                del self.lookup[key]
                return node
        raise KeyError("pop from an empty priority queue")
    
    def GetBestNode(self):
        """Alias for pop() for compatibility"""
        return self.pop()
    
    def contains_by_key(self, key):
        return key in self.lookup
    
    def contains(self, node):
        return (node.i, node.j) in self.lookup
    
    def get_by_key(self, key):
        return self.lookup.get(key)
    
    def is_empty(self):
        return len(self.lookup) == 0


class CloseSet:
    '''
    CloseSet class represents the CLOSED list of nodes already explored
    '''
    
    def __init__(self):
        self.lookup = {}
        self.elements = self.lookup  # Alias for compatibility
    
    def add(self, node):
        key = (node.i, node.j)
        if key not in self.lookup:
            self.lookup[key] = node
    
    def AddNode(self, node):
        """Alias for add() for compatibility"""
        self.add(node)
    
    def contains(self, node):
        return (node.i, node.j) in self.lookup
    
    def WasExpanded(self, node):
        """Alias for contains() for compatibility"""
        return self.contains(node)


def ComputeCost(i1, j1, i2, j2):
    """
    Computes cost of simple moves between cells
    """
    if abs(i1 - i2) + abs(j1 - j2) == 1:  # cardinal move
        return 1
    else:  # diagonal move
        return math.sqrt(2)


def ManhattanDistance(i1, j1, i2, j2):
    """
    Calculate the Manhattan distance between two positions
    """
    return abs(i1 - i2) + abs(j1 - j2)


def MakePath(node):
    """
    Makes a path from the node to the start node
    Returns both the path coordinates and the total length
    """
    path = []
    current = node
    while current is not None:
        path.append(current)
        current = current.parent
    path.reverse()
    
    total_length = node.g if node else 0
    return path, total_length


def CheckMove(i1, j1, i2, j2, t, obstacles):
    """
    Check if a move from (i1,j1) to (i2,j2) at time t is valid considering dynamic obstacles
    """
    for obs in obstacles:
        if t < len(obs) and t > 0:
            if obs[t][0] == i2 and obs[t][1] == j2:
                return False
            if obs[t-1][0] == i2 and obs[t-1][1] == j2 and obs[t][0] == i1 and obs[t][1] == j1:
                return False
        else:
            if obs[-1][0] == i2 and obs[-1][1] == j2:
                return False
    return True


def AStarTimesteps(gridMap, iStart, jStart, iGoal, jGoal, obstacles, heuristicFunction=ManhattanDistance):
    """
    A* algorithm with timesteps for dynamic obstacles
    """
    OPEN = OpenSet()
    CLOSED = CloseSet()
    
    StartNode = Node((iStart, jStart), 0)  # g equals t
    GoalNode = Node((iGoal, jGoal))
    OPEN.add(StartNode)
    
    while not OPEN.is_empty():
        current = OPEN.GetBestNode()
        
        if current.i == GoalNode.i and current.j == GoalNode.j:
            return (True, current, list(CLOSED.elements.values()), list(OPEN.lookup.values()))
        
        if CLOSED.WasExpanded(current):
            continue
            
        CLOSED.AddNode(current)
        
        for neighbor in gridMap.GetNeighbors(current.i, current.j):
            if CheckMove(current.i, current.j, neighbor[0], neighbor[1], current.g + 1, obstacles):
                state = Node((neighbor[0], neighbor[1]))
                state.parent = current
                state.g = current.g + 1
                state.h = heuristicFunction(neighbor[0], neighbor[1], GoalNode.i, GoalNode.j)
                state.F = state.g + state.h
                OPEN.add(state)
    
    return (False, None, list(CLOSED.lookup.values()), list(OPEN.lookup.values()))


def Dijkstra(gridMap, start, goal, diagonalMoves=False):
    """
    Dijkstra's algorithm implementation
    """
    OPEN = OpenSet()
    CLOSED = CloseSet()
    
    startNode = Node(start)
    goalNode = Node(goal)
    OPEN.add(startNode)
    
    while not OPEN.is_empty():
        currentNode = OPEN.pop()
        CLOSED.add(currentNode)
        
        if currentNode == goalNode:
            return True, currentNode, list(CLOSED.lookup.values()), list(OPEN.lookup.values())
        
        neighbors = gridMap.GetNeighbors(currentNode.i, currentNode.j)
        for ni, nj in neighbors:
            neighborNode = Node((ni, nj))
            
            if CLOSED.contains(neighborNode):
                continue
            
            cost = ComputeCost(currentNode.i, currentNode.j, ni, nj)
            new_g = currentNode.g + cost
            
            key = (ni, nj)
            if not OPEN.contains_by_key(key) or new_g < OPEN.get_by_key(key).g:
                neighborNode.g = new_g
                neighborNode.h = 0  # Dijkstra doesn't use heuristic
                neighborNode.F = neighborNode.g + neighborNode.h
                neighborNode.parent = currentNode
                OPEN.add(neighborNode)
    
    return False, None, list(CLOSED.lookup.values()), list(OPEN.lookup.values())


def Draw(gridMap, paths, obstacles, filename='animated_trajectories'):
    '''
    Auxiliary function that visualizes the environment, agent paths and dynamic obstacles.
    Creates an animated GIF showing movement over time.
    '''
    k = 20  # Scale factor for visualization
    quality = 5  # Animation frames per step
    hIm = gridMap.height * k
    wIm = gridMap.width * k
    
    # Find maximum path length
    maxlen = 0
    for path in paths:
        maxlen = max(maxlen, len(path))
    
    step = 0
    images = []
    
    # Generate random colors for different paths
    colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) 
              for _ in range(len(paths))]
    
    while step < maxlen:
        for frame in range(quality):
            # Create new image for this frame
            im = Image.new('RGB', (wIm, hIm), color='white')
            draw = ImageDraw.Draw(im)
            
            # Draw static obstacles
            for i in range(gridMap.height):
                for j in range(gridMap.width):
                    if gridMap.cells[i][j] == 1:
                        draw.rectangle((j * k, i * k, (j + 1) * k - 1, (i + 1) * k - 1), 
                                     fill=(70, 80, 80))
            
            # Draw agent paths with smooth interpolation
            for path_idx in range(len(paths)):
                current_step = min(len(paths[path_idx]) - 1, step)
                next_step = min(len(paths[path_idx]) - 1, step + 1)
                
                curNode = paths[path_idx][current_step]
                nextNode = paths[path_idx][next_step]
                
                # Handle both Node objects and coordinate tuples
                if hasattr(curNode, 'i') and hasattr(curNode, 'j'):
                    cur_i, cur_j = curNode.i, curNode.j
                    next_i, next_j = nextNode.i, nextNode.j
                else:
                    cur_i, cur_j = curNode[0], curNode[1]
                    next_i, next_j = nextNode[0], nextNode[1]
                
                # Interpolate position for smooth animation
                interpolation = frame / quality if step < len(paths[path_idx]) - 1 else 0
                
                pos_j = cur_j + interpolation * (next_j - cur_j) + 0.2
                pos_i = cur_i + interpolation * (next_i - cur_i) + 0.2
                
                draw.ellipse((pos_j * k, pos_i * k, 
                            (pos_j + 0.6) * k - 1, (pos_i + 0.6) * k - 1), 
                           fill=(0, 200, 200), width=0)
            
            # Draw dynamic obstacles with smooth interpolation
            for obs_idx in range(len(obstacles)):
                current_step = min(len(obstacles[obs_idx]) - 1, step)
                next_step = min(len(obstacles[obs_idx]) - 1, step + 1)
                
                curNode = obstacles[obs_idx][current_step]
                nextNode = obstacles[obs_idx][next_step]
                
                # Interpolate position for smooth animation
                interpolation = frame / quality if step < len(obstacles[obs_idx]) - 1 else 0
                
                pos_j = curNode[1] + interpolation * (nextNode[1] - curNode[1]) + 0.2
                pos_i = curNode[0] + interpolation * (nextNode[0] - curNode[0]) + 0.2
                
                draw.ellipse((pos_j * k, pos_i * k, 
                            (pos_j + 0.6) * k - 1, (pos_i + 0.6) * k - 1), 
                           fill=(50, 50, 50), width=0)
            
            images.append(im)
        
        step += 1
    
    # Save as animated GIF
    if images:
        images[0].save(f'./{filename}.gif', save_all=True, append_images=images[1:], 
                      optimize=False, duration=500//quality, loop=0)


def Img(filename='animated_trajectories.gif'):
    """
    Display the generated GIF file
    """
    try:
        from IPython.display import Image as IPImage
        return IPImage(filename=filename)
    except:
        print(f"Animation saved as {filename}")
        return None


# Now you can run:
# %time SimpleTest(AStarTimesteps, 0, ManhattanDistance)