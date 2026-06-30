import numpy as np
from scipy.sparse import coo_matrix, diags
import matplotlib.pyplot as plt
import heapq

def maze_to_graph(maze):
    """
    Purpose: 
        Convert a 2D maze to a sparse adjacency matrix. Cells are assigned IDs in column-wise order. 
        Walls are assigned pseudo IDs of -1. Cells can be adjacent in north, west, south and east directions. 
        Diagonal adjacency and self-loops are not considered.

    Args:
        maze (np.ndarray): 2D array representing a maze, where 1 = cell, 0 = wall.

    Returns:
        adjacency (scipy.sparse.coo_matrix): Sparse adjacency matrix of shape (num_cells, num_cells)
        ids (np.ndarray): 2D array input of size mapping each maze cell to its node ID corresponding to the 
                          adjacency matrix and each wall to a pseudo ID of -1.
    """
    # ----- ASSIGN CELL IDs -----

    ids = -np.ones_like(maze, dtype=int)
    cell_ids = np.flatnonzero(maze.T) # Transpose for column-wise ordering
    ids.T.flat[cell_ids] = np.arange(cell_ids.size)

    # Define number of nodes 
    num_cells = cell_ids.size

    # ----- BUILD SPARSE ADJACENCY MATRIX FOR NEIGHBOUR CONNECTIONS -----

    # At entry (r,c) in the matrix we will have 1 if cells r and c are adjacent (north, south, east, west).
    # As self connections are not considered, the matrix will have a zero diagonal.

    row_parts = []
    col_parts = []

    # Define mask for north and south directions
    vertical_mask = (ids[1:, :] != -1) & (ids[:-1, :] != -1)

    # North: Connect (i,j) with (i-1,j) when both are cells
    row_parts.append(ids[1:, :][vertical_mask])
    col_parts.append(ids[:-1, :][vertical_mask])

    # South: Connect (i,j) with (i+1,j) when both are cells
    row_parts.append(ids[:-1, :][vertical_mask])
    col_parts.append(ids[1:, :][vertical_mask])

    # Define mask for west and east directions
    horizontal_mask = (ids[:, 1:] != -1) & (ids[:, :-1] != -1)

    # West: Connect (i,j) with (i,j-1) when both are cells
    row_parts.append(ids[:, 1:][horizontal_mask])
    col_parts.append(ids[:, :-1][horizontal_mask])

    # East: Connect (i,j) with (i, j+1) when both are cells
    row_parts.append(ids[:, :-1][horizontal_mask])
    col_parts.append(ids[:, 1:][horizontal_mask])

    # Stack adjacency coordinates
    row = np.concatenate(row_parts)
    col = np.concatenate(col_parts)

    # Build sparse matrix
    data = np.ones(row.size, dtype=int)
    adjacency = coo_matrix((data, (row, col)), shape=(num_cells, num_cells))

    return adjacency, ids

def assembly_with_BC(adjacency, ids, boundary):
    """
    Purpose: 
        Build FEM system Au = b for Laplace's equation on a graph using a sparse graph Laplacian and
        Dirichlet BCs u(entry node) = 1 and u(exit node) = 0. If a node has degree zero, it is considered 
        removed from the graph, and the solution is later set to zero in that node.

    Args:
        adjacency (scipy.sparse.coo_matrix): Sparse adjacency matrix of shape (num_cells, num_cells)
        boundary (np.ndarray): 2x2 array where boundary[0,:] are coordinates entry node and boundary[1,:] 
                               are coordinates of exit node.

    Returns:
        A (scipy.sparse.csr_matrix): Sparse coefficient matrix
        b (np.ndarray): Right-hand side vector
        keep_mask (np.ndarray): mask with zeros at excluded nodes and ones elsewhere.
    """
    # Define number of nodes 
    num_nodes = adjacency.shape[0]

    # ----- BUILD GRAPH LAPLACIAN -----
    degrees = adjacency.sum(axis=1).A1
    L = diags(degrees) - adjacency

    # ----- INITIALIZE RHS -----
    b = np.zeros(num_nodes)

    # Convert to LIL for efficient row modification
    L = L.tolil()

    # ----- IMPOSE DIRICHLET BOUNDARY CONDITIONS -----
    entry_node = ids[boundary[0,0],boundary[0,1]]
    exit_node = ids[boundary[1,0],boundary[1,1]]

    # Entry: u = 1
    L[entry_node,:] = 0
    L[entry_node, entry_node] = 1
    b[entry_node] = 1

    # Exit: u = 0
    L[exit_node,:] = 0
    L[exit_node,exit_node] = 1
    b[exit_node] = 0

    # ----- REMOVE ISOLATED SINGLE NODES -----
    # Boolean mask of nodes to keep
    # Keep node if degree > 0 OR if it is a boundary node
    keep_mask = (degrees > 0) | np.isin(np.arange(num_nodes), [entry_node, exit_node])
    
    # Convert to CSR for efficient slicing
    L = L.tocsr()
    A = L[keep_mask,:][:,keep_mask]
    b = b[keep_mask]
    
    return A.tocsr(), b, keep_mask

def extract_steepest_descent_path(maze, boundary, u, tol=1e-12):
    """
    Purpose:
        Extract a path from the entry to the exit by following a non-increasing path
        of the finite element solution of Laplace's equation. At each step, the algorithm
        prefers neighboring cells with lower function values, and uses plateau traversal
        to handle regions of equal function value.

    Args:
        maze (np.ndarray): 2D maze array (1 = cell, 0 = wall).
        boundary (np.ndarray): 2x2 array where boundary[0,:] are coordinates of the entry node and 
                               boundary[1,:] are coordinates of the exit node.
        u (np.ndarray): 2D array of FEM solution values with the same shape as maze.

    Returns:
        path_coords (list of tuple): Ordered list of (row, col) coordinates describing
                                    the extracted path from entry to exit.
    """
    start = tuple(boundary[0])
    goal = tuple(boundary[1])

    neighbours_offset = [(-1,0),(1,0),(0,-1),(0,1)]

    # Check if coordinates are within maze bounds and represents a walkable cell
    def valid(p):
        r, c = p
        return (0 <= r < maze.shape[0] and
                0 <= c < maze.shape[1] and
                maze[r, c] == 1)

    # ----- Initialize priority queue -----
    # Each entry is (u-value, counter, node)
    # This ensures we always prioritize a move to the lowest function value
    pq = []
    counter = 0

    # Initialize search from the start node
    heapq.heappush(pq, (u[start], counter, start))
    counter += 1

    # Store previous node in search tree
    came_from = {start: None}

    # Stores the smallest function value we have seen when we arrived at a specific node during the search process
    best_val = {start: u[start]}

    # ----- Search loop -----
    while pq:
        # Extract node with smallest u-value
        _, _, current = heapq.heappop(pq)

        if current == goal:
            break

        row, col = current

        # Explore neighbours
        for drow, dcol in neighbours_offset:
            neighbour = (row + drow, col + dcol)

            # Skip invalid moves
            if not valid(neighbour):
                continue
            
            # Get function value in relevant neighbour node
            val = u[neighbour]

            # Only allow non-increasing moves
            if val <= best_val[current] + tol:
                if neighbour not in best_val or val < best_val[neighbour]:
                    best_val[neighbour] = val
                    came_from[neighbour] = current
                    heapq.heappush(pq, (val, counter, neighbour))
                    counter += 1

    # ----- Reconstruct path -----
    path = []
    node = goal

    if node not in came_from:
        print("Warning: no path found")
        return []

    while node is not None:
        path.append(node)
        node = came_from[node]

    return path[::-1]

def plot_solution(maze, boundary, ids, u, path_coords, show):
    '''
    Purpose: 
        Create figure with maze and solution, incl. steepest descent path, plotted side by side.

    Args:
        maze (np.ndarray): 2D array representing a maze, where 1 = cell, 0 = wall.
        boundary (np.ndarray): 2x2 array where boundary[0,:] are coordinates entry node and boundary[1,:] 
                               are coordinates of exit node.
        ids (np.ndarray): 2D array input of size mapping each maze cell to its node ID corresponding to the 
                          adjacency matrix and each wall to a pseudo ID of -1.
        u (np.ndarray): 2D array of solution function values (same shape as maze).
        path_coords (list): List of tuples, indicating coordinates of cells in path.
        show (Bool): Flag controlling if the plot should be shown.
        
    Returns:
        fig (matplotlib.figure.Figure): Matplotlib figure containing the maze and solution plots.
    '''
    # Convert solution values to floats and set function value to NaN at wall positions
    u_plot = u.astype(float)
    u_plot[ids == -1] = np.nan

    # Initialize figure and parameters
    fig = plt.figure(constrained_layout=True)
    gs = fig.add_gridspec(1, 2)
    marker_size = max(1, 200/max(maze.shape))

    # ----- MAZE PLOT -----
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(maze, origin='upper', cmap='binary_r', interpolation='nearest')
    # Mark entry and exit cell
    ax0.scatter(boundary[:,1], boundary[:,0], s=5*marker_size, color='red')
    ax0.axis('off')
    ax0.set_title("Maze")

    # ----- SOLUTION PLOT -----
    ax1 = fig.add_subplot(gs[0, 1])
    # Create colormap for function values and set walls to be black
    solmap = plt.cm.viridis.copy()
    solmap.set_bad(color='black')
    im = ax1.imshow(u_plot, origin='upper', cmap=solmap, interpolation='nearest')
    ax1.axis('off')
    ax1.set_title("Solution")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.05, pad=0.05)
    cbar.set_label("Function value", fontstyle='italic')
    # Mark steepest descent path
    pi, pj = zip(*path_coords)
    ax1.plot(pj, pi, color='red', linewidth=1)
    # Show plot
    if show:
        plt.show()

    return fig