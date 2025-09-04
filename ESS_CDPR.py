import cv2
import numpy as np
from utilities import *
from scipy.linalg import ldl, solve_triangular
from qpsolvers import solve_ls, solve_qp
from scipy.optimize import minimize, LinearConstraint, NonlinearConstraint
import time
import matplotlib.animation as animation
from drawnow import drawnow
import quantecon as qe
import imageio.v3 as iio
import io
from PIL import Image
import imageio
import os
from pathlib import Path
import pyvista as pv


class ESS_CDPR:
    def __init__(self, robot_description_file: str):
        with open(robot_description_file, 'rb') as f:
            robot = pickle.load(f)
        self.vertices = robot['vertices']
        self.tetrahedra = robot['tetrahedra']
        self.pp_idx = robot['pp_idx']
        self.pulley_location = robot['pulley_location_EE']
        self.foot_idx = robot['foot_idx']
        self.EE_configure = robot['EE_configure']
        self.gravity_dir = robot['gravity_vec']
        self.nCable = len(self.pp_idx)
        self.N44 = np.eye(4) - 1/4*np.ones((4, 4))
        self.N22 = np.eye(2) - 1/2*np.ones((2, 2))
        self.num_tetrahedra = len(self.tetrahedra)
        self.num_vertices = len(self.vertices)
        self.N1212 = np.zeros((12, 12))
        self.nMoving = self.num_vertices - len(self.foot_idx)
        self.idxAll_2_idxMoving = [-1 for _ in range(self.num_vertices)]
        self.idxMoving_2_idxAll = []
        idx_moving = 0
        for i in range(self.num_vertices):
            if i not in self.foot_idx:
                self.idxAll_2_idxMoving[i] = idx_moving
                self.idxMoving_2_idxAll.append(i)
                idx_moving += 1
        for i in range(4):
            for j in range(3):
                for k in range(4):
                    if k==i:
                        self.N1212[3*i+j, 3*k+j] = 3.0/4.0
                    else:
                        self.N1212[3*i+j, 3*k+j] = -1.0/4.0
        self.N66 = np.zeros((6, 6))
        for i in range(2):
            for j in range(3):
                for k in range(2):
                    if k==i:
                        self.N66[3*i+j, 3*k+j] = 1.0/2.0
                    else:
                        self.N66[3*i+j, 3*k+j] = -1.0/2.0
        self.triangle_list = []
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            # check if already in the triangle list
            for j in range(4):
                for k in range(j+1, 4):
                    for l in range(k+1, 4):
                        triangle = [tet[j], tet[k], tet[l]]
                        triangle.sort()
                        if triangle not in self.triangle_list:
                            self.triangle_list.append(triangle)
        self.triangle_list = np.array(self.triangle_list)
        
        self.vol_list = [0 for _ in range(self.num_tetrahedra)]
        for i in range(self.num_tetrahedra):
            self.vol_list[i] = cal_vol_tet(self.vertices[self.tetrahedra[i]])
        self.weight_list = self.vol_list.copy()
        self.weight_cable = max(self.weight_list) * 5
        self.original_tet_sk = []
        for i in range(self.num_tetrahedra):
            cur_tet = np.zeros((4, 3))
            for j in range(4):
                idx = self.tetrahedra[i][j]
                cur_tet[j, :] = self.vertices[idx, :]
            cur_tet_sk = self.N44 @ cur_tet
            self.original_tet_sk.append(cur_tet_sk)
        self.original_cable_sk = []
        for i in range(self.nCable):
            cur_cable = np.zeros((2, 3))
            idx_c = self.pp_idx[i]
            cur_cable[0, :] = self.vertices[idx_c, :]
            cur_cable[1, :] = self.pulley_location[i, :]
            cur_cable_sk = self.N22 @ cur_cable
            self.original_cable_sk.append(cur_cable_sk)
        self.add_material_properties()
        self.gravity_vec = np.zeros((3*self.num_vertices, 1))
        self.mass_mat = np.zeros((3*self.num_vertices, 3*self.num_vertices))
        self.W_mat = np.zeros((3*self.num_vertices, 3*self.num_vertices))
        for i in range(self.num_tetrahedra):
            mass_tet = self.weight_list[i] * self.density
            for j in range(4):
                idx = self.tetrahedra[i][j]
                for k in range(3):
                    self.mass_mat[3*idx+k, 3*idx+k] += mass_tet / 4.0
                    self.gravity_vec[3*idx+k,0] += mass_tet * 9.81 / 4.0 * self.gravity_dir[k]

        self.mu = 0.5 # friction coefficient
        self.n_conefaces = 8
        self.friction_dirs = np.zeros((self.n_conefaces,3))
        angle_between = np.pi*2/self.n_conefaces
        for i in range(self.n_conefaces):
            self.friction_dirs[i, 0] = np.cos(i*angle_between)
            self.friction_dirs[i, 1] = np.sin(i*angle_between)
        self.EE_mass = 2 # 5kg
        self.EE_I = np.eye(3) * self.EE_mass/12*(self.EE_configure[0]**2 + self.EE_configure[1]**2 + self.EE_configure[2]**2)
        self.initialize_robot_config()

    def initialize_robot_config(self):
        # get initial configuration part
        initial_foot_pos_1 = np.array([[550,550,0],[-550,550,0],[-550,-550,0],[550,-550,0]])*1e-3
        starting_EE_config = [0,0,0.2,0,0,0]
        starting_ESS_Q_1 = self.get_ESS_config_fixedfeet(initial_foot_pos_1, self.vertices_2_Q(self.vertices),gravity = False)
        # self.visualize_robot(starting_ESS_Q_1, starting_EE_config)
        self.initial_foot_pos =  np.array([[450,450,0],[-450,450,0],[-450,-450,0],[450,-450,0]])*1e-3
        starting_ESS_Q = self.get_ESS_config_fixedfeet(self.initial_foot_pos, starting_ESS_Q_1, gravity = True)
        starting_EE_pp = self.get_EE_pp(starting_EE_config)
        starting_ESS_config = self.Q_2_vertices(starting_ESS_Q)
        self.visualize_robot(starting_ESS_Q, starting_EE_config)
        self.initial_cable_length = self.get_cable_length_Q(starting_ESS_Q, starting_EE_config)
        print("initial cable length is: ", self.initial_cable_length)
        ESS_Q_list, EE_config_list = self.get_config_lengthInput([self.initial_cable_length], starting_ESS_Q, starting_EE_config, [0.1])
        self.initial_ESS_Q = ESS_Q_list[-1]
        self.initial_EE_config = EE_config_list[-1]
        self.initial_cable_length = self.get_cable_length_Q(self.initial_ESS_Q, self.initial_EE_config)
        # self.animate_sequence(ESS_Q_list, EE_config_list)

    def get_ESS_config_fixedfeet(self, feet_poses, starting_Q, gravity = True):
        feet_poses = feet_poses.flatten()
        feet_idxs = []
        for idx in self.foot_idx:
            feet_idxs.append(idx*3)
            feet_idxs.append(idx*3+1)
            feet_idxs.append(idx*3+2)
        known_vals = {}
        for i in range(len(feet_idxs)):
            known_vals[feet_idxs[i]] = feet_poses[i]
        Q_a = starting_Q.copy()
        Q_last = Q_a.copy()
        max_iter = 1000
        tol = 1e-6
        all2unknowns = [-1 for _ in range(3*self.num_vertices)]
        unknowns2all = [0 for _ in range(3*self.nMoving)]
        for i in range(self.num_vertices):
            if self.idxAll_2_idxMoving[i] != -1:
                all2unknowns[3*i] = self.idxAll_2_idxMoving[i]*3
                all2unknowns[3*i + 1] = self.idxAll_2_idxMoving[i]*3 + 1
                all2unknowns[3*i + 2] = self.idxAll_2_idxMoving[i]*3 + 2
        # print("all2unknowns: ", all2unknowns)
        for i in range(self.nMoving):
            unknowns2all[3*i] = self.idxMoving_2_idxAll[i]*3
            unknowns2all[3*i + 1] = self.idxMoving_2_idxAll[i]*3 + 1
            unknowns2all[3*i + 2] = self.idxMoving_2_idxAll[i]*3 + 2
        # print("unknowns2all: ", unknowns2all)
        for i in range(max_iter):
            Q_last = Q_a.copy()
            R_list_1212 = self.cal_rotation_Q(Q_a)
            Ke_list, Ke0_list = self.cal_Ke_lists(R_list_1212)
            K_mat = self.assemble_K(Ke_list)
            f0 = self.assemble_f0(Ke0_list)
            if gravity:
                b_vec = f0 + self.gravity_vec
            else:
                b_vec = f0
            Q_a = solve_with_known_values(K_mat, b_vec, known_vals, all2unknowns, unknowns2all)
            diff = np.linalg.norm(Q_a - Q_last)/self.num_vertices
            if diff < 1e-6:
                break
        return Q_a
        
    def get_config_lengthInput(self, target_cable_length_list, starting_ESS_Q, starting_EE_config, time_list):
        ESS_Q_d = np.zeros_like(starting_ESS_Q)
        EE_config_d = np.zeros_like(starting_EE_config)
        cur_length = self.get_cable_length_Q(starting_ESS_Q, starting_EE_config)
        n_points = len(time_list)
        time_d = time_list.copy()
        h = 0.001
        ESS_Q = starting_ESS_Q.copy()
        EE_config = starting_EE_config.copy()
        ESS_Q_list = []
        EE_config_list = []
        tol = 1e-6
        for i in range(0, n_points-1):
            time_d[i+1] = time_list[i+1]-time_list[i]
        for i in range(n_points):
            tar_cable_length = target_cable_length_list[i]
            diff_cl = [0 for _ in range(self.nCable)]
            length_v = [0 for _ in range(self.nCable)]
            time_diff = time_d[i]
            for j in range(self.nCable):
                diff_cl[j] = tar_cable_length[j] - cur_length[j]
                length_v[j] = diff_cl[j] / time_diff
            cur_t = 0
            while cur_t < time_diff:
                ESS_Q_last = ESS_Q.copy()
                EE_config_last = EE_config.copy()
                ESS_Q, ESS_Q_d, EE_config, EE_config_d, cur_length = self.step_lengthInput(ESS_Q, ESS_Q_d, EE_config, EE_config_d, cur_length, length_v, h)
                for j in range(self.nCable):
                    diff_cl[j] = tar_cable_length[j] - cur_length[j]
                    length_v[j] = diff_cl[j] / h
                    # length_v[j] = diff_cl[j] / (time_diff-cur_t)
                # print("cur time: ", round(cur_t,2), "length_v: ", np.round(length_v,2))
                ESS_Q_list.append(ESS_Q)
                EE_config_list.append(EE_config)
                diff = np.linalg.norm(ESS_Q - ESS_Q_last)/self.num_vertices + np.linalg.norm(EE_config_last - EE_config)
                if diff < 1e-9:
                    break
                cur_t += h
        return ESS_Q_list, EE_config_list
            

# KEY EQUATION!!!
    def step_lengthInput(self, ESS_Q, ESS_Q_d, EE_config, EE_config_d, cur_length, length_v, h):
        target_cable_length = cur_length.copy()
        for i in range(self.nCable):
            target_cable_length[i] += h * length_v[i]
        R_list_1212 = self.cal_rotation_Q(ESS_Q)
        Ke_list, Ke0_list = self.cal_Ke_lists(R_list_1212)
        K_mat = self.assemble_K(Ke_list)
        f0 = self.assemble_f0(Ke0_list)
        A_mat = self.mass_mat/h + h * K_mat
        A_inv = np.linalg.inv(A_mat)
        b_vec = -K_mat @ (ESS_Q + h * ESS_Q_d) + f0 + self.gravity_vec
        dv_ESS_free = A_inv @ b_vec
        dv_ESS_free.reshape((3*self.num_vertices, 1))
        ESS_Q_free = ESS_Q + h * ESS_Q_d + h * dv_ESS_free
        dv_EE_free = np.array([0, 0, -9.81*h, 0, 0, 0])
        mpv_free = EE_config_d + dv_EE_free
        EE_config_free = EE_config + h*mpv_free
        # print("EE_config_free: ", EE_config_free)
        pp_free = self.get_EE_pp(EE_config_free)
        phi_cable = np.zeros((self.nCable,1))
        contact_idx = []
        deltas = [] # deviations from original to all directions, list of lists
        H_all = np.zeros((1+self.n_conefaces, 3*self.num_vertices))
        for i in range(self.num_vertices):
            if ESS_Q_free[3*i + 2] < 0:
                contact_idx.append(i)
                delta_this = [0 for _ in range(2+self.n_conefaces)]
                delta_this[0] = ESS_Q_free[3*i + 2]
                dev_xy = np.array([ESS_Q_free[3*i,0]-ESS_Q[3*i,0], ESS_Q_free[3*i+1,0]-ESS_Q[3*i+1,0], 0])
                for j in range(self.n_conefaces):
                    delta_this[j+1] = dev_xy[0]*self.friction_dirs[j,0] + dev_xy[1]*self.friction_dirs[j,1]
                deltas.append(delta_this)
        for i in range(self.nCable):
            phi_cable[i] = target_cable_length[i] - cur_length[i]
        # print("phi_cable: ", np.round(phi_cable.flatten(), 4))
        nContact = len(contact_idx)
        M_LCP = np.zeros(((2+self.n_conefaces)*nContact + self.nCable, (2+self.n_conefaces)*nContact+self.nCable))
        q_LCP = np.zeros(((2+self.n_conefaces)*nContact + self.nCable, 1))
        H_cable = np.zeros((self.nCable, 3*self.num_vertices))
        for i in range(nContact):
            H = np.zeros((1+self.n_conefaces, 3*self.num_vertices))
            H[0, 3*contact_idx[i]+2] = 1 # support force
            H_all[0, 3*contact_idx[i]+2] = 1
            for j in range(self.n_conefaces):
                H[j+1, 3*contact_idx[i]] = self.friction_dirs[j, 0]
                H[j+1, 3*contact_idx[i]+1] = self.friction_dirs[j, 1]
                H_all[j+1, 3*contact_idx[i]] = self.friction_dirs[j, 0]
                H_all[j+1, 3*contact_idx[i]+1] = self.friction_dirs[j, 1]
            starting_row = i*(2+self.n_conefaces)
            starting_col = i*(2+self.n_conefaces)
            for j in range(self.n_conefaces + 1):
                for k in range(self.n_conefaces + 1):
                    M_LCP[starting_row + j, starting_col + k] = H[j] @ A_inv @ H[k].T * h
            for j in range(self.n_conefaces):
                M_LCP[starting_row + 1 + j, starting_col + 1 + self.n_conefaces] = 1
                M_LCP[starting_row + 1 + self.n_conefaces, starting_col + 1 + j] = -1
            M_LCP[starting_row + 1 + self.n_conefaces, starting_col] = self.mu
            q_LCP[starting_row] = deltas[i][0]
            for j in range(self.n_conefaces):
                q_LCP[starting_row + j + 1, 0] = deltas[i][j + 1]
        for i in range(self.nCable):
            unit_vec = (ESS_Q_free[3*self.pp_idx[i]:3*self.pp_idx[i]+3]).flatten() - pp_free[i,:].flatten()
            unit_vec = unit_vec/np.linalg.norm(unit_vec)
            # print("unit vec: ", unit_vec)
            H_cable[i, 3*self.pp_idx[i]] = unit_vec[0]
            H_cable[i, 3*self.pp_idx[i]+1] = unit_vec[1]
            H_cable[i, 3*self.pp_idx[i]+2] = unit_vec[2]
        subM_LCP = H_cable @ A_inv @ H_cable.T * h
        for i in range(self.nCable):
            q_LCP[(2+self.n_conefaces)*nContact + i, 0] = phi_cable[i]
            for j in range(self.nCable):
                M_LCP[(2+self.n_conefaces)*nContact + i, (2+self.n_conefaces)*nContact + j] = subM_LCP[i, j]
        q_LCP = q_LCP.flatten()
        # print("M_LCP subM: ", M_LCP[(2+self.n_conefaces)*nContact:, (2+self.n_conefaces)*nContact:])
        # print("q_LCP cable part: ", q_LCP[(2+self.n_conefaces)*nContact:])
        lcp_sol = qe.optimize.lcp_lemke(M_LCP, q_LCP)
        if not lcp_sol.success:
            print("lcp failed: ")
            return ESS_Q, ESS_Q_d, EE_config, EE_config_d, cur_length
        forces = lcp_sol.z
        # forces, exit_code, exit_string = lemkelcp(M_LCP, q_LCP)
        # if exit_code != 0:
        #     print("LCP failed")
        #     return ESS_Q, ESS_Q_d, EE_config, EE_config_d, cur_length
        
        force_ground = np.zeros((nContact, 1+self.n_conefaces))
        for i in range(nContact):
            for j in range(1+self.n_conefaces):
                force_ground[i,j] += forces[i*(2 + self.n_conefaces) + j]
        forces_all = np.zeros((3*self.num_vertices, 1))
        cable_force = forces[(2+self.n_conefaces)*nContact:].reshape((self.nCable,1))
        print("cable forces: ", np.round(cable_force.flatten(),4))
        for i in range(nContact):
            forces_all[3*contact_idx[i]+2, 0] += force_ground[i, 0]
            for j in range(self.n_conefaces):
                force_ground_this = force_ground[i, j+1] * self.friction_dirs[j]
                for k in range(3):
                    forces_all[3*contact_idx[i]+k, 0] += force_ground_this[k]
        dv_ESS_cor = A_inv @ (forces_all - H_cable.T @ cable_force)
        dv_ESS = dv_ESS_free + dv_ESS_cor
        ESS_Q = ESS_Q + h * (ESS_Q_d + dv_ESS)
        # EE's dynamic TBD
        Rmat_EE = euler_2_Rmat(EE_config_free[3], EE_config_free[4], EE_config_free[5])
        torque_EE = np.zeros((3,1))
        force_EE = np.zeros((3,1))
        for i in range(self.nCable):
            pp_rotated_i = Rmat_EE @ self.pulley_location[i,:].flatten()
            unit_vec = (ESS_Q[3*self.pp_idx[i]:3*self.pp_idx[i]+3]).flatten() - pp_free[i,:].flatten()
            unit_vec = unit_vec/np.linalg.norm(unit_vec)
            force_vec_i = unit_vec * cable_force[i]
            torque_i = np.cross(pp_rotated_i, force_vec_i)
            for j in range(3):
                force_EE[j,0] += force_vec_i[j]
                torque_EE[j,0] += torque_i[j]
        dv_EE_trans = h * 1/self.EE_mass * force_EE
        dv_EE_trans = dv_EE_trans.reshape((3,1))
        v_EE_rot = EE_config_d[3:].flatten()
        # print(torque_EE - np.cross(v_EE_rot, self.EE_I @ v_EE_rot).reshape((3,1)))
        acc_EE_rot = np.linalg.inv(self.EE_I) @ (torque_EE - np.cross(v_EE_rot, self.EE_I @ v_EE_rot).reshape((3,1)))
        dv_EE_rot = acc_EE_rot * h
        dv_EE_rot = dv_EE_rot.reshape((3,1))
        dv_EE_config = np.vstack((dv_EE_trans,dv_EE_rot))
        EE_config_d = EE_config_d + dv_EE_config.flatten()
        EE_config = EE_config + h * EE_config_d
        cur_length = self.get_cable_length_Q(ESS_Q, EE_config)
        return ESS_Q, ESS_Q_d, EE_config, EE_config_d, cur_length

# fem part 
    def add_material_properties(self):
        self.Youngs_modulus = 4.2e6
        self.Poisson_ratio = 0.4
        self.density = 1160
        self.Bmat_list = []
        self.stiffness_matrix_list = []
        E = self.Youngs_modulus
        nu = self.Poisson_ratio
        # Dmat is the material stiffness matrix, 12x12
        l = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        self.Dmat = np.array([[l + 2 * mu, l, l, 0., 0., 0.],[l , l+ 2 * mu, l, 0., 0., 0.],[l , l, l+ 2 * mu, 0., 0., 0.],[0, 0, 0, mu, 0, 0],[0, 0, 0, 0, mu, 0],[0, 0, 0, 0, 0, mu]])
        for i in range(self.num_tetrahedra):
            Bmat = np.zeros((6, 12))
            one_over_6_vol = 1.0 / (6.0 * self.weight_list[i])
            tet = self.tetrahedra[i]
            x1 = self.vertices[tet[0], 0]
            x2 = self.vertices[tet[1], 0]
            x3 = self.vertices[tet[2], 0]
            x4 = self.vertices[tet[3], 0]
            y1 = self.vertices[tet[0], 1]
            y2 = self.vertices[tet[1], 1]
            y3 = self.vertices[tet[2], 1]
            y4 = self.vertices[tet[3], 1]
            z1 = self.vertices[tet[0], 2]
            z2 = self.vertices[tet[1], 2]
            z3 = self.vertices[tet[2], 2]
            z4 = self.vertices[tet[3], 2]
            b1 = (y2 * (z3 - z4) + y3 * (z4 - z2) + y4 * (z2 - z3)) * one_over_6_vol
            b2 = (y1 * (z4 - z3) + y3 * (z1 - z4) + y4 * (z3 - z1)) * one_over_6_vol
            b3 = (y1 * (z2 - z4) + y2 * (z4 - z1) + y4 * (z1 - z2)) * one_over_6_vol
            b4 = (y1 * (z3 - z2) + y2 * (z1 - z3) + y3 * (z2 - z1)) * one_over_6_vol
            c1 = (z2 * (x3 - x4) + z3 * (x4 - x2) + z4 * (x2 - x3)) * one_over_6_vol
            c2 = (z1 * (x4 - x3) + z3 * (x1 - x4) + z4 * (x3 - x1)) * one_over_6_vol
            c3 = (z1 * (x2 - x4) + z2 * (x4 - x1) + z4 * (x1 - x2)) * one_over_6_vol
            c4 = (z1 * (x3 - x2) + z2 * (x1 - x3) + z3 * (x2 - x1)) * one_over_6_vol
            d1 = (x2 * (y3 - y4) + x3 * (y4 - y2) + x4 * (y2 - y3)) * one_over_6_vol
            d2 = (x1 * (y4 - y3) + x3 * (y1 - y4) + x4 * (y3 - y1)) * one_over_6_vol
            d3 = (x1 * (y2 - y4) + x2 * (y4 - y1) + x4 * (y1 - y2)) * one_over_6_vol
            d4 = (x1 * (y3 - y2) + x2 * (y1 - y3) + x3 * (y2 - y1)) * one_over_6_vol
            Bmat = np.array([[b1, 0, 0, b2, 0, 0, b3, 0, 0, b4, 0, 0],
                             [0, c1, 0, 0, c2, 0, 0, c3, 0, 0, c4, 0], 
                             [0, 0, d1, 0, 0, d2, 0, 0, d3, 0, 0, d4],
                             [c1, b1, 0, c2, b2, 0, c3, b3, 0, c4, b4, 0],
                             [0, d1, c1, 0, d2, c2, 0, d3, c3, 0, d4, c4],
                             [d1, 0, b1, d2, 0, b2, d3, 0, b3, d4, 0, b4]])
            self.Bmat_list.append(Bmat)
            self.stiffness_matrix_list.append(np.dot(np.dot(Bmat.T, self.Dmat), Bmat) * self.vol_list[i])

    def assemble_K(self, Ke_list):
        K = np.zeros((3*self.num_vertices, 3*self.num_vertices))
        for i in range(self.num_tetrahedra):
            tet = self.tetrahedra[i]
            for j in range(4):
                idxj = tet[j]
                for k in range(4):
                    idxk = tet[k]
                    K[3*idxj:3*idxj+3, 3*idxk:3*idxk+3] += Ke_list[i][3*j:3*j+3, 3*k:3*k+3]
        return K

    def assemble_f0(self, Ke0_list):
        f0 = np.zeros((3*self.num_vertices, 1))
        q0e = np.zeros((12, 1))
        for i in range(self.num_tetrahedra):
            q0e = np.zeros((12, 1))
            for j in range(4):
                idx = self.tetrahedra[i][j]
                q0e[3*j:3*j+3, 0] = self.vertices[idx,:]
            f0e = Ke0_list[i] @ q0e
            for j in range(4):
                idx = self.tetrahedra[i][j]
                f0[3*idx:3*idx+3, 0] += f0e[3*j:3*j+3, 0]
        return f0

    def cal_Ke_lists(self, R_list_1212):
        Ke_list = [np.zeros((12, 12)) for _ in range(self.num_tetrahedra)]
        Ke0_list = [np.zeros((12, 12)) for _ in range(self.num_tetrahedra)]
        for i in range(self.num_tetrahedra):
            Ke_list[i] = R_list_1212[i] @ self.stiffness_matrix_list[i] @ R_list_1212[i].T @ self.N1212
            Ke0_list[i] = R_list_1212[i] @ self.stiffness_matrix_list[i] @ self.N1212
        return Ke_list, Ke0_list

    def cal_rotation_Q(self, Q):
        R_list = [np.zeros((12, 12)) for _ in range(self.num_tetrahedra + self.nCable)]
        for i in range(self.num_tetrahedra):
            cur_tet = np.zeros((4, 3))
            for j in range(4):
                idx = self.tetrahedra[i][j]
                cur_tet[j, :] = Q[3*idx:3*idx+3].reshape((3,))
            cur_tet_sk = self.N44 @ cur_tet
            u, s, vh = np.linalg.svd(cur_tet_sk.T @ self.original_tet_sk[i])
            R_this = u @ vh
            for j in range(4):
                R_list[i][3*j:3*j+3, 3*j:3*j+3] = R_this
        return R_list

    def cal_rotation_cable(self, Q):
        R_list = [np.zeros((6, 6)) for _ in range(self.nCable)]
        for i in range(self.nCable):
            cur_cable = np.zeros((2, 3))
            
            idx = self.pp_idx[i]
            cur_cable[0, :] = Q[3*idx:3*idx+3].reshape((3,))
            cur_cable[1, :] = self.pulley_location[i, :]
            cur_cable_sk = self.N22 @ cur_cable
            u, s, vh = np.linalg.svd(cur_cable_sk.T @ self.original_cable_sk[i])
            R_this = u @ vh
            for j in range(2):
                R_list[i][3*j:3*j+3, 3*j:3*j+3] = R_this
        return R_list

    def Q_2_vertices(self, Q):
        """
        Convert the Q vector back to the vertices.
        """
        vertices = np.zeros((self.num_vertices, 3))
        for i in range(self.num_vertices):
            vertices[i, :] = Q[3*i:3*i+3, 0]
        return vertices
    
    def vertices_2_Q(self, vertices):
        """
        Convert the vertices back to the Q vector.
        """
        Q = np.zeros((3*self.num_vertices, 1))
        for i in range(self.num_vertices):
            Q[3*i:3*i+3, 0] = vertices[i, :]
        return Q

    def get_EE_pp(self, EE_config):
        transx = EE_config[0]
        transy = EE_config[1]
        transz = EE_config[2]
        angle_x = EE_config[3]
        angle_y = EE_config[4]
        angle_z = EE_config[5]
        R_mat = euler_2_Rmat(angle_x, angle_y, angle_z)
        EE_pp = np.zeros_like(self.pulley_location)
        for i in range(self.nCable):
            EE_pp[i] = R_mat @ self.pulley_location[i] + EE_config[:3]
        return EE_pp

    def get_cable_length_Q(self, ESS_Q, EE_config):
        EE_pp = self.get_EE_pp(EE_config)
        cable_length = [0 for _ in range(self.nCable)]
        for i in range(self.nCable):
            cable_length[i] = np.linalg.norm(ESS_Q[3*self.pp_idx[i]:3*self.pp_idx[i]+3].flatten()-EE_pp[i].flatten())
        return cable_length

# visualization part
    def visualize_robot(self, ESS_Q, EE_config):
        verts = self.Q_2_vertices(ESS_Q)
        mesh = pv.PolyData(verts)
        mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
        plotter = pv.Plotter()
        plotter.add_mesh(mesh, color='grey', show_edges=True, opacity = 0.2)
        EE_pp = self.get_EE_pp(EE_config)
        cube = pv.Cube(center=(0,0,0), x_length=self.EE_configure[0], y_length=self.EE_configure[1], z_length=self.EE_configure[2])
        Rmat = euler_2_Rmat(EE_config[3], EE_config[4], EE_config[5])
        transform_matrix = np.eye(4)  # Initialize 4x4 identity matrix
        transform_matrix[:3, :3] = Rmat  # Set rotation component
        transform_matrix[:3, 3] = EE_config[:3]
        cube.transform(transform_matrix, inplace=True)
        # Add lines
        for i in range(self.nCable):
            plotter.add_lines(np.array([EE_pp[i], verts[self.pp_idx[i]]]), color='green')
        # add fixed verts
        
        plotter.add_mesh(cube, color='blue', show_edges=True)
        plotter.show_grid()
        plotter.show_axes()
        # plotter.camera_position = [(0.6, -0.3, 0.3), (0, 0, 0), (0, -1, 0)] 
        # make axis equal
        plotter.set_scale(1, 1, 1)
        plotter.show()

    def animate_sequence(self, ESS_Q_list, EE_config_list, filename = "animation.mp4", fps = 30):
        output_dir = Path("frames")
        output_dir.mkdir(exist_ok=True)
        n_frames = len(ESS_Q_list)
        plotter = pv.Plotter(off_screen=True)
        frames = []
        # plotter.open_movie("animation.mp4")
        for i in range(n_frames):
            plotter.clear()
            ESS_Q = ESS_Q_list[i]
            EE_config = EE_config_list[i]
            verts = self.Q_2_vertices(ESS_Q)
            mesh = pv.PolyData(verts)
            mesh.faces = np.hstack([[4, *tet] for tet in self.tetrahedra])
            plotter.add_mesh(mesh, color='grey', show_edges=True, opacity = 0.2)
            EE_pp = self.get_EE_pp(EE_config)
            cube = pv.Cube(center=(0,0,0), x_length=self.EE_configure[0], y_length=self.EE_configure[1], z_length=self.EE_configure[2])
            Rmat = euler_2_Rmat(EE_config[3], EE_config[4], EE_config[5])
            transform_matrix = np.eye(4)  # Initialize 4x4 identity matrix
            transform_matrix[:3, :3] = Rmat  # Set rotation component
            transform_matrix[:3, 3] = EE_config[:3]
            cube.transform(transform_matrix, inplace=True)
            # Add lines
            for j in range(self.nCable):
                plotter.add_lines(np.array([EE_pp[j], verts[self.pp_idx[j]]]), color='green')
            # add fixed verts
            plotter.add_mesh(cube, color='blue', show_edges=True)
            plotter.show_grid()
            plotter.show_axes()
            # make axis equal
            plotter.set_scale(1, 1, 1)
            frame = plotter.screenshot(return_img=True)
            frame_path = output_dir / f"frame_{i:03d}.png"
            # Convert RGB (PyVista output) to BGR (OpenCV format) and save
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(frame_path), frame_bgr)
            frames.append(frame_path)
        frame = cv2.imread(str(frames[0]))
        height, width, _ = frame.shape

        # Initialize OpenCV video writer
        output_video = filename
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec for MP4
        video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # Write frames to video
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            video_writer.write(frame)

        # Release the video writer
        video_writer.release()

        # Clean up temporary frame files
        for frame_path in frames:
            os.remove(frame_path)
        output_dir.rmdir()

        plotter.close()

if __name__ == "__main__":
    pickleFilename = 'MODELS/ESS_CDPR_1.pickle'
    ess_cdpr = ESS_CDPR(pickleFilename)
    tar_cable_length = ess_cdpr.initial_cable_length.copy()
    tar_cable_length[5] += 0.3
    tar_cable_length[6] -= 0.2
    tar_cable_length[7] -= 0.3
    tar_cable_length[4] -= 0.2
    ESS_Q_list, EE_config_list = ess_cdpr.get_config_lengthInput([tar_cable_length], ess_cdpr.initial_ESS_Q, ess_cdpr.initial_EE_config, [0.3])
    print("final cable length is: ", ess_cdpr.get_cable_length_Q(ESS_Q_list[-1], EE_config_list[-1]))   
    print("command cable length is: ", tar_cable_length)
    ess_cdpr.visualize_robot(ESS_Q_list[-1], EE_config_list[-1])
    ess_cdpr.animate_sequence(ESS_Q_list, EE_config_list, filename = "test_cable_length_ESScdpr.mp4")
    
