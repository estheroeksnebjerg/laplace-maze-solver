from functions import maze_to_graph, assembly_with_BC, extract_steepest_descent_path, plot_solution
import numpy as np
from scipy.sparse.linalg import spsolve
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Solve maze using FEM Laplacian")
    parser.add_argument("--maze", type=str, required=True,
                        help="Path to maze file")
    parser.add_argument("--boundary", type=str, required=True,
                        help="Path to boundary file")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Path to save outputs (if omitted, outputs are not saved)")
    parser.add_argument("--show", action="store_true",
                        help="Show plot interactively")
    args = parser.parse_args()

    # ----- LOAD DATA -----    
    
    maze = np.load(args.maze)
    boundary = np.load(args.boundary)

    # ----- SOLVE PDE ON GRAPH -----

    # Graph representation: Convert maze to adjacency matrix and node ids
    adjacency, ids = maze_to_graph(maze)
    # Assembly coefficient matrix and RHS for linear system using the FEM and get mask for included nodes
    A, b, keep_mask = assembly_with_BC(adjacency, ids, boundary)
    # Solve system
    u_reduced = spsolve(A, b)

    # ----- EXTEND SOLUTION -----

    # Create an array mapping all node IDs to function values, fill 0 for walls and isolated single cells
    # (NB: Nodes for to isolated single cells are excluded from lin. system, see assembly_with_BC)
    node_to_u = np.zeros(ids.max()+1)
    node_to_u[keep_mask] = u_reduced

    # ----- MAP SOLUTION TO MAZE GRID -----

    # Map solution values to maze grid
    u_final = np.zeros_like(ids, dtype=float)
    mask = ids >= 0
    u_final[mask] = node_to_u[ids[mask]]
    # Get steepest descent path
    path_coords = extract_steepest_descent_path(maze, boundary, u_final)

    # ----- CREATE AND SAVE SOLUTION MATRIX AND PLOT -----

    if (args.outdir or args.show):
        # Create solution plot
        fig = plot_solution(maze, boundary, ids, u_final, path_coords, args.show)
        # Save outputs
        if args.outdir:
            # Create folder in output directory
            folder = Path(args.outdir) / "output"
            folder.mkdir(parents=True, exist_ok=True)
            # Save plot
            plot_path = folder / "plot.png"
            fig.savefig(plot_path)
            print(f"Saved plot to {plot_path}")
            # Save function values
            fvals_path = folder / "fvals.npy"
            np.save(fvals_path, u_final)
            print(f"Saved array of function values to {fvals_path}")
            # Save steepest descent path
            path_path = folder / "path.npy"
            np.save(path_path, np.array(path_coords))
            print(f"Saved array of steepest descent path to {path_path}")

if __name__ == "__main__":
    main()