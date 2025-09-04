import numpy as np
# from lemkelcp import lemketableau
import quantecon as qe
from scipy.interpolate import make_interp_spline,griddata,bisplrep, bisplev
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import KDTree
import open3d as o3d
from scipy.ndimage import gaussian_filter
from scipy import interpolate
from scipy.optimize import minimize
import time
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree
from scipy.linalg import solve
from scipy.spatial import Delaunay
import random
from scipy.spatial.distance import cdist
import pickle
from lemkelcp import lemkelcp


def get_rotation(local_tri_sk, initial_tri_sk):
    # find the rotation matrix between a_rotated_sk and a_sk using svd
    U, S, VT = np.linalg.svd(np.dot(local_tri_sk.T, initial_tri_sk))
    R_svd = np.dot(U, VT)
    return R_svd

def euler_2_Rmat(angle_x, angle_y, angle_z):
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(angle_x), -np.sin(angle_x)],
                    [0, np.sin(angle_x), np.cos(angle_x)]])
    R_y = np.array([[np.cos(angle_y), 0, np.sin(angle_y)],
                    [0, 1, 0],
                    [-np.sin(angle_y), 0, np.cos(angle_y)]])
    R_z = np.array([[np.cos(angle_z), -np.sin(angle_z), 0],
                    [np.sin(angle_z), np.cos(angle_z), 0],
                    [0, 0, 1]])
    R = np.dot(R_z, np.dot(R_y, R_x))
    return R

def cal_vol_tet(tet):
    """
    Calculate the volume of a tetrahedron given its vertices.

    Parameters:
    - tet: A 4x3 numpy array containing the vertices of the tetrahedron.

    Returns:
    - volume: The volume of the tetrahedron.
    """
    # Extract the vertices
    a, b, c, d = tet
    # Calculate the volume using the determinant formula
    volume = np.abs(np.linalg.det(np.array([a - d, b - d, c - d])) / 6)
    return volume


def solve_with_known_values(A, b, known_values, all2unknowns, unknowns2all):
    """
    Solve a linear system Ax = b, incorporating known values in x, and return the complete solution vector x.

    Parameters:
    - A: numpy.ndarray (m x n), the coefficient matrix.
    - b: numpy.ndarray (m,), the right-hand side vector.
    - known_values: dict {int: float}, where keys are 0-based indices of known variables in x,
                    and values are their known values.

    Returns:
    - x: numpy.ndarray (n,), the complete solution vector with known and computed values.
    - unknown_indices: list of int, the 0-based indices of the unknown variables.

    Raises:
    - ValueError: If inputs are invalid or the system is unsolvable.
    """
    # print("mat A shape: ", np.shape(A))
    n_all = len(all2unknowns)
    n_unknowns = len(unknowns2all)
    known_indices = sorted(known_values.keys())
    A_reduced = A[unknowns2all][:, unknowns2all]

    b_reduced = b[unknowns2all]
    b_2add = np.zeros_like(b_reduced)
    for i_known in known_indices:
        for j in range(n_all):
            if all2unknowns[j] != -1:
                b_2add[all2unknowns[j]] -= A[j, i_known] * known_values[i_known]
    b_reduced = b_reduced + b_2add
    x_reduced = np.linalg.inv(A_reduced) @ b_reduced
    x_final = np.zeros((n_all,1))
    for i_known in known_indices:
        x_final[i_known] = known_values[i_known]
    for i in range(n_unknowns):
        x_final[unknowns2all[i]] = x_reduced[i]
    return x_final



    

if __name__ == "__main__":
    A = np.zeros((6,6))
    print(A)
    print(A[[1,2,3]][:,[3,4,5]])