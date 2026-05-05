from typing import List, Tuple, Dict, Set
import numpy as np
import heapq
from math import sqrt
import matplotlib.pyplot as plt

# 4.2 Helper functions
def create_node(position: Tuple[int, int], g: float = float('inf'), h: float = 0.0, parent: Dict = None) -> Dict:
    return {
        'position': position,
        'g': g,
        'h': h,
        'f': g + h,
        'parent': parent
    }

def calculate_heuristic(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
    # Sử dụng khoảng cách Manhattan cho di chuyển 4 hướng
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

def get_valid_neighbors(grid: np.ndarray, position: Tuple[int, int]) -> List[Tuple[int, int]]:
    x, y = position
    rows, cols = grid.shape
    
    # CHỈ giữ lại 4 hướng: Lên, Xuống, Trái, Phải (Theo yêu cầu thực hành)
    possible_moves = [
        (x + 1, y), (x - 1, y), # Xuống, Lên
        (x, y + 1), (x, y - 1)  # Phải, Trái
    ]
    
    valid = []
    for nx, ny in possible_moves:
        if 0 <= nx < rows and 0 <= ny < cols: # Trong phạm vi lưới
            if grid[nx, ny] != 1: # Không phải vật cản
                valid.append((nx, ny))
    return valid

def get_movement_cost(grid: np.ndarray, position: Tuple[int, int]) -> int:
    # Lấy chi phí dựa trên loại ô (Yêu cầu mục 5)
    cell_value = grid[position]
    if cell_value == 0: return 1
    if cell_value == 2: return 3
    if cell_value == 3: return 5
    return 1 # Mặc định

def reconstruct_path(goal_node: Dict) -> List[Tuple[int, int]]:
    path = []
    current = goal_node
    while current is not None:
        path.append(current['position'])
        current = current['parent']
    return path[::-1]

# 4.3 Main A* algorithm implementation
def find_path(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
    start_node = create_node(
        position=start,
        g=0,
        h=calculate_heuristic(start, goal)
    )
    
    open_list = [(start_node['f'], start)]
    open_dict = {start: start_node}
    closed_set = set()

    while open_list:
        _, current_pos = heapq.heappop(open_list)
        
        if current_pos == goal:
            return reconstruct_path(open_dict[current_pos])
            
        closed_set.add(current_pos)
        current_node = open_dict[current_pos]

        for neighbor_pos in get_valid_neighbors(grid, current_pos):
            if neighbor_pos in closed_set:
                continue
                
            # Chi phí g = g cũ + chi phí của ô hàng xóm (Yêu cầu mục 5)
            move_cost = get_movement_cost(grid, neighbor_pos)
            tentative_g = current_node['g'] + move_cost
            
            if neighbor_pos not in open_dict or tentative_g < open_dict[neighbor_pos]['g']:
                neighbor = create_node(
                    position=neighbor_pos,
                    g=tentative_g,
                    h=calculate_heuristic(neighbor_pos, goal),
                    parent=current_node
                )
                open_dict[neighbor_pos] = neighbor
                heapq.heappush(open_list, (neighbor['f'], neighbor_pos))
                
    return []

# 4.4 Visualization (Sửa đổi để hiển thị các loại địa hình)
def plot_grid(grid: np.ndarray, path: List[Tuple[int, int]]) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    # Sử dụng colormap để phân biệt: 0-Trắng, 1-Đen(Vật cản), 2-Nâu(Bùn), 3-Xám(Đá)
    ax.imshow(grid, cmap='Accent', interpolation='none')
    
    if path:
        path_x = [p[1] for p in path]
        path_y = [p[0] for p in path]
        ax.plot(path_x, path_y, color='red', marker='o', markersize=4, label='Path')
        
        ax.plot(path[0][1], path[0][0], color='green', marker='s', markersize=10, label='Start')
        ax.plot(path[-1][1], path[-1][0], color='blue', marker='s', markersize=10, label='Goal')

    ax.legend()
    plt.title("A* Pathfinding with Terrain Costs")
    plt.show()

# 4.5 Main function
def main():
    # Tạo lưới 20x20
    grid = np.zeros((20, 20))
    
    # Thiết lập chướng ngại vật (1)
    grid[5:15, 10] = 1 
    grid[5, 5:15] = 1
    
    # Thiết lập vùng bùn lầy (2) - Chi phí 3
    grid[10:14, 5:9] = 2
    
    # Thiết lập vùng đá (3) - Chi phí 5
    grid[15:18, 12:16] = 3

    start_pos = (2, 2)
    goal_pos = (18, 18)

    path = find_path(grid, start_pos, goal_pos)
    
    if path:
        print(f"Tìm thấy đường đi với {len(path)} bước!")
        plot_grid(grid, path)
    else:
        print("Không tìm thấy đường đi!")

if __name__ == "__main__":
    main()