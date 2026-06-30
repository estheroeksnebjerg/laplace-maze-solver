# Solving Maze Puzzles with Laplace's Equation

This repository provides code for solving 2D mazes using the Finite Element Method with Laplace's equation. 

## Overview

The solver consists of four main steps:

1. Convert the maze into a graph.
2. Assemble the finite element system corresponding to Laplace's equation.
3. Solve the resulting sparse linear system.
4. Recover the maze path by following the steepest descent of the harmonic solution.

## The Graph Representation of a Maze
Before solving a maze, it is first mapped to its graph representation. A free cell in the maze is represented by a node and two nodes are connected by an edge if there is no wall between the corresponding free cells. Note that the implementation in this repository does not support diagonal moves and therefore the considered valid moves are: North, West, South and East. Furthermore, we assume square unit length cells. In Figure 1 shows an example of a maze with its graph representation visualized in red on top of it.

<figure style="text-align: center;">
  <img src="Images/graphrep.jpeg" width="500">
  <figcaption style="font-style: italic;">Figure 1: A maze and its graph representation shown in red. The black lines represent maze walls.</figcaption>
</figure>

## Laplace's Equation and The Finite Element Method

To find a path through a maze, we can use the Finite Element Method to solve Laplace's equation with Dirichlet boundary conditions. Our domain or mesh, $\overline{\Omega}$, consists of the graph nodes and elements corresponding to the graph edges. First, we define the entry and exit cells in the maze, and the corresponding entry and exit nodes with coordinates $(x_{entry},y_{entry})$ and $(x_{exit},y_{exit})$. The boundary, $\partial\Omega$, of our domain will then be defined as

$$ \partial\Omega := \{(x_{entry},y_{entry}), (x_{exit},y_{exit})\}.$$

### A Boundary Value Problem and its Weak Formulation

We want to solve the boundary value problem

$$\begin{cases} 
\Delta u = 0, & (x,y)\in\Omega, \\
u(x_{entry},y_{entry}) = 1, \\
u(x_{exit},y_{exit}) = 0.
\end{cases}
$$

Multiplying by a test function, $v$, satisfying the corresponding homogeneous Dirichlet boundary conditions and using Green's identity we can obtain the weak formulation of the problem

$$\int_\Omega \nabla u \cdot \nabla v \,\ \mathrm{d}A=0.$$

Since every element of the mesh is either a horizontal or vertical unit line segment, we can divide the domain into a horizontal and vertical part denoted $\Omega_x$ and $\Omega_y$, respectively. Thus, the weak formulation decomposes into contributions from one-dimensional horizontal and vertical elements:

$$\int_{\Omega_x} u'v' \,\ \mathrm{d}x + \int_{\Omega_y} u'v' \,\ \mathrm{d}y=0.$$

Assume that our domain contains $M$ nodes and $N$ elements. Let $\hat{u}=\sum_{i=1}^M\hat{u}_iN_i,$ represent the finite element solution, where $\hat{u}_i$ is the function value for the finite element solution in node $i,$ and $N_i$ is the linear basis function associated with node $i.$ Examples of two basis functions are illustrated in Figure 2. 

<figure style="text-align: center;">
  <img src="Images/basisfun.png" width="500">
  <figcaption style="font-style: italic;"> Figure 2: Examples of basis functions related to two nodes in a maze graph representation.</figcaption>
</figure>

Clearly, when restricted to a single element, each basis function can be seen as a local basis function of a single variable. Furthermore, on each element at most two basis functions are nonzero. Now, denote $N_i$ restricted to element $n$ by $N^{(n)}_i,$ $i\in\{1,...,M\},$ $n\in\{1,...,N\}.$ Assume without loss of generalization that the entry node is node $1$ and the exit node is node $M$. Inserting the representation of $u$ in the weak formulation and letting $v=N_j,$ $j=2,...,M-1,$ then yields the system of equations

$$
    \sum_{i=1}^M \hat{u}_i\left(\int_{\Omega_x} N_i'N_j'\,\ \mathrm{d}x+\int_{\Omega_y} N_i'N_j'\,\ \mathrm{d}y\right)=0, \quad j=2,...,M-1,
$$

with $\hat{u}_1=1$ and $\hat{u}_M=0$ from the boundary conditions.

### Obtaining a System of Linear Equations

Clearly, $N^{(n)\prime}_i N^{(n)\prime}_j=-1$ for $i\neq j,$ if nodes $i$ and $j$ are connected by element $n$, and $N_i^{(n)\prime}N_i^{(n)\prime}=1.$ If nodes $i$ and $j$ are not connected by element $n$ in the maze graph, then $N_i ^{(n)\prime}N_j ^{(n)\prime}=0.$ Therefore, the system above is equivalent to 
$$
    \sum_{c=1}^M a_{r,c}\hat{u}_c=0, \quad r=2,...,M-1,
$$
where 
$$
a_{r,c}=\begin{cases}
-1,        & r\neq c \text{ and }r\sim c, \\[6pt]
\deg(r),          & r=c, \\[6pt]
0, & \text{otherwise}.
\end{cases}
$$
Here $r\sim c$ denotes the relation that node $r$ is connected to node $c$ by some element, and $\deg(r)$ refers to the degree of node $r$ in the usual graph setting.

Finally, this shows that our system of equations can be written in matrix form as $A\hat{u}=b,$ where 
$$
A =
\begin{bmatrix}
1 & 0 &  0 &  \dots & 0 & 0\\
a_{2,1} & a_{2,2} & a_{2,3} & \dots & a_{2,M-1} & a_{2,M}\\
a_{3,1} & a_{3,2} & a_{3,3} & \dots & a_{3,M-1} & a_{3,M}\\
\vdots & \vdots  & \vdots & \ddots & \vdots & \vdots\\
a_{M-1,1} & a_{M-1,2} & a_{M-1,3} & \dots & a_{M-1,M-1} & a_{M-1,M} \\
0 &  0 & 0 & 0 & 0 & 1
\end{bmatrix}, \quad \hat{u}=\begin{bmatrix}\hat{u}_1\\\hat{u}_2\\\hat{u}_3\\\vdots\\\hat{u}_{M-1}\\\hat{u}_M\end{bmatrix}, \quad b=\begin{bmatrix}1\\0\\0\\\vdots\\0\\0\end{bmatrix}.
$$

### Obtaining the Solution Path

The remaining step is to solve $A\hat{u}=b.$ Solving this system yields a function value $\hat{u}_i$ in each node $i,$ $i=1,...,M,$ and because solutions to Laplace's equation are harmonic, the minimum and maximum will be attained at the boundary. This implies that interior nodes do not form strict local extrema.

A path through the maze can therefore be extracted by following the discrete gradient of $\hat{u}$ starting from the entry node and moving toward the exit. In this implmentation, the algorithm selects in at each step a neighboring node with a smaller function value, ensuring a non-increasing sequence of values along the path. In cases where multiple neighbors have equal values (due to symmetry or numerical precision), a deterministic tie-breaking strategy is used to continue the descent.

## Implementation and Usage

The implementation in this repository assumes mazes represented as a binary 2D array. Here, free cells are represented by ones, while walls are represented by zeros. The outermost walls of a matrix are not included in the representation. A maze and its binary array representation can be seen in Figure 3.

<figure style="text-align: center;">
  <img src="Images/arrayrep.jpeg" width="500">
  <figcaption style="font-style: italic;"> Figure 3: A maze and its binary array representation.</figcaption>
</figure>

Given the binary representation, the maze can be mapped to its graph representation, and using also the coordinates of the exit and entry cells the linear system can be assembled.

### Repository Structure

| File/Directory | Description |
|----------------|-------------|
| `solve_maze.py` | Command-line interface |
| `functions.py` | Functions for graph construction, FEM assembly, path extraction, and visualization |
| `Images/` | Figures used in the README |
| `TestMazes/` | Example mazes |
| `TestBoundaries/` | Example boundary files |

### Running the Maze Solver

The maze solver is executed from the command line using:

```bash
python solve_maze.py --maze <maze_file.npy> --boundary <boundary_file.npy> [--show] [--outdir <output_directory>]
```

#### Required Arguments

- `--maze <maze_file.npy>`  
  Path to a `.npy` file containing the maze as a binary 2D NumPy array as described above.

- `--boundary <boundary_file.npy>`  
  Path to a `.npy` file containing a 2×2 NumPy array:
  ```
  [[entry_row, entry_col],
   [exit_row,  exit_col]]
  ```
  The first row specifies the entry cell coordinates,  
  the second row specifies the exit cell coordinates.

#### Optional Arguments

- `--show`  
  If provided, displays a visualization of the maze, the FEM solution, and the computed path.

- `--outdir <output_directory>`  
  The output consists of a solution plot, a NumPy array containing the FEM solution values (with the same shape as the input maze), and a NumPy array containing the coordinates of the computed path. If omitted, no output files are saved.

### Example Usage

Running this

```bash
python solve_maze.py \
    --maze "TestMazes/test6.npy" \
    --boundary "TestBoundaries/test6.npy" \
    --show \
    --outdir .
```
Will save the output files in the working directory and show the following plot:

<figure style="text-align: center;">
  <img src="Images/example.png" width="500">
  <figcaption style="font-style: italic;"> Figure 4: Example of maze solution.</figcaption>
</figure>

