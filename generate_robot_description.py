import numpy as np
import pickle
import pyvista as pv

def generate_robot_description(pickleFilename: str, robot_model: str, pullpoints_surface, pulley_location_EE, EE_configure, gravity_dir = None):
    with open(robot_model, 'r') as f:
        num_vert, num_tet = map(int, f.readline().split())
        vertices = np.array([list(map(float, f.readline().split())) for _ in range(num_vert)])
        tetrahedra = np.array([list(map(int, f.readline().split())) for _ in range(num_tet)])
    vertices = vertices * 1e-3
    nCable = len(pullpoints_surface)
    pp_idx = [0 for _ in range(len(pullpoints_surface))]
    for i, pp in enumerate(pullpoints_surface):
        pp_idx[i] = np.argmin(np.linalg.norm(vertices - pp, axis=1))
    print(f"pullpoints_surface indices: {pp_idx}")
    for i in range(nCable):
        vertices[pp_idx[i]] = pullpoints_surface[i]
    minx = np.min(vertices[:, 0])
    maxx = np.max(vertices[:, 0])
    miny = np.min(vertices[:, 1])
    maxy = np.max(vertices[:, 1])
    minz = np.min(vertices[:, 2])
    maxz = np.max(vertices[:, 2])

    foot_idx = [0 for _ in range(4)]
    foot_idx[0] = np.argmin(np.linalg.norm(vertices - np.array([maxx, maxy, minz]), axis=1))
    foot_idx[1] = np.argmin(np.linalg.norm(vertices - np.array([minx, maxy, minz]), axis=1))
    foot_idx[2] = np.argmin(np.linalg.norm(vertices - np.array([minx, miny, minz]), axis=1))
    foot_idx[3] = np.argmin(np.linalg.norm(vertices - np.array([maxx, miny, minz]), axis=1))

    if gravity_dir is None:
        gravity_dir = np.array([0, 0, -1.0])

    mesh = pv.PolyData(vertices)
    mesh.faces = np.hstack([[4, *tet] for tet in tetrahedra])
    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color='lightblue', show_edges=True)
    
    # Add pullpoints
    pullpoints = vertices[pp_idx]
    plotter.add_points(pullpoints, color='red', point_size=10, render_points_as_spheres=True)
    
    # Add pulley locations
    plotter.add_points(pulley_location_EE, color='green', point_size=10, render_points_as_spheres=True)

    # add EE configure as a cube
    cube = pv.Cube(center=(0, 0, 0), x_length=EE_configure[0], y_length=EE_configure[1], z_length=EE_configure[2])
    plotter.add_mesh(cube, color='blue', show_edges=True)

    # show foot idx
    for i in range(4):
        plotter.add_points(vertices[foot_idx[i]], color='orange', point_size=10, render_points_as_spheres=True)
    # Add lines
    for i in range(nCable):
        plotter.add_lines(np.array([pulley_location_EE[i], vertices[pp_idx[i]]]), color='green')
    # visulize workspace points
    

    plotter.show_grid()
    plotter.show_axes()
    # make axis equal
    plotter.set_scale(1, 1, 1)
    plotter.show()

    # write each input to a pickle file in the folderName
    with open(pickleFilename, 'wb') as f:
        pickle.dump({
            'vertices': vertices,
            'tetrahedra': tetrahedra,
            'pp_idx': pp_idx,
            'pulley_location_EE': pulley_location_EE,
            'foot_idx': foot_idx,
            'EE_configure': EE_configure,
            'gravity_vec': gravity_dir
        }, f)
    

if __name__ == "__main__":
    pickleFilename = 'MODELS/ESS_CDPR_1.pickle'
    robot_model = 'MODELS/outer_surface.tet'
    pp_location_surface = np.array([[300, 0, 0], [0, 300, 0], [-300,0,0],[0,-300,0],[600,600,0],[-600,600,0],[-600,-600,0],[600,-600,0]])*1e-3
    pulley_location_EE = np.array([[80,0,80], [0,80,80],[-80,0,80],[0,-80,80], [80,80,-80], [-80,80,-80],[-80,-80,-80], [80,-80,-80]]) *1e-3
    pulley_location_EE[:,2] += 0.01
    EE_configure=[0.16, 0.16, 0.188]
    generate_robot_description(pickleFilename, robot_model, pp_location_surface, pulley_location_EE, EE_configure, gravity_dir=None)
    print(f"Robot description saved to {pickleFilename}")
    
