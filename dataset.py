import torch
import numpy as np

def rotate_vectors(v, u, theta):
    cos_theta = torch.cos(theta).unsqueeze(1)
    sin_theta = torch.sin(theta).unsqueeze(1)
    dot = torch.sum(u * v, dim=1, keepdim=True)
    cross = torch.cross(u, v, dim=1)
    v_rot = v * cos_theta + cross * sin_theta + u * dot * (1 - cos_theta)
    return v_rot

def random_rotate_around_forward(R):
    N = R.shape[0]
    theta = torch.rand(N) * 2.0 * torch.pi
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    
    Rz = torch.zeros((N, 3, 3), dtype=R.dtype, device=R.device)
    Rz[:, 0, 0] = cos_t
    Rz[:, 0, 1] = -sin_t
    Rz[:, 1, 0] = sin_t
    Rz[:, 1, 1] = cos_t
    Rz[:, 2, 2] = 1.0

    return torch.bmm(R, Rz)


def generate_rotation(forward):
    z = torch.tensor(([0.0, 0.0, 1.0],))
    gu = z.repeat((forward.shape[0], 1))
    gu[(z * forward).sum(dim=1) >= 0.999] = torch.tensor(([1.0, 0.0, 0.0]))
    right = torch.nn.functional.normalize(torch.cross(gu, forward, dim=1), dim=1)
    up = torch.cross(forward, right, dim=1)
    R = torch.stack([right, up, forward], dim=2)
    return R    

def generate_random_vector(dir, angle):
    cos_theta = torch.cos(angle / 2.0)
    num_vecs = dir.shape[0]
    z = torch.rand((num_vecs)) * (1.0 - cos_theta) + cos_theta
    phi = torch.rand(num_vecs) * 2.0 * torch.pi
    sin_theta = torch.sqrt(1 - z ** 2)

    local = torch.stack([
        sin_theta * torch.cos(phi),
        sin_theta * torch.sin(phi),
        z
    ], axis=1)
    return (generate_rotation(dir) @ local[:, :, None]).squeeze(dim=2)

def reflect(i, n):
    return i - 2.0 * torch.sum(i * n, dim=1, keepdim=True) * n

def visualize_debug(vectors, up, forward, R, I):
            import open3d as o3d
            origin = np.array([0.0, 0.0, 0.0])
            up_np = up.cpu().numpy()
            up_points = np.array([origin - up_np, origin + up_np])
            up_lines = [[0, 1]]
            up_colors = [[0.0, 0.0, 0.0]]
            up_line = o3d.geometry.LineSet()
            up_line.points = o3d.utility.Vector3dVector(up_points)
            up_line.lines = o3d.utility.Vector2iVector(up_lines)
            up_line.colors = o3d.utility.Vector3dVector(up_colors)

            def get_line_origin(f, color, scale=1.0):
                f_np = f.cpu().numpy()
                f_points = np.array([origin, origin + f_np * scale])
                f_lines = [[0, 1]]
                f_colors = [color]
                f_line = o3d.geometry.LineSet()
                f_line.points = o3d.utility.Vector3dVector(f_points)
                f_line.lines = o3d.utility.Vector2iVector(f_lines)
                f_line.colors = o3d.utility.Vector3dVector(f_colors)
                return f_line

            f_line = get_line_origin(forward, [0.0, 0.0, 1.0], 2.0)
            i_line = get_line_origin(-I, [0.0, 1.0, 0.0], 2.0)
            r_line = get_line_origin(R, [0.6, 0.3, 0.0], 2.0)

            vectors_np = vectors.cpu().numpy()
            N = vectors_np.shape[0]

            points = [ [0.0, 0.0, 0.0] ] + (vectors_np * 0.5).tolist()
            lines = [ [0, i+1] for i in range(N) ]

            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(points)
            line_set.lines = o3d.utility.Vector2iVector(lines)

            colors = [[1, 0, 0] for _ in range(N)]
            line_set.colors = o3d.utility.Vector3dVector(colors)

            o3d.visualization.draw_geometries([up_line, f_line, i_line, r_line, line_set])

def generate_paths(num_paths, num_interactions, dist_scale, noise_scale, use_random_dist=True, enable_diffraction=False, diffraction_chance=0.2):
    gt_points = torch.zeros((num_interactions + 2, num_paths, 3))
    gt_us = torch.zeros((num_interactions + 2, num_paths, 3))
    gt_vs = torch.zeros((num_interactions + 2, num_paths, 3))
    gt_ns = torch.zeros((num_interactions + 2, num_paths, 3))
    is_diff = torch.zeros((num_interactions + 2, num_paths), dtype=torch.bool)
    unopt_points = torch.zeros((num_interactions + 2, num_paths, 3))

    dir = torch.rand((num_paths, 3)) + 1e-6
    dir /= torch.linalg.norm(dir, axis=1, keepdim=True)
    dist = 0.1 + (torch.rand((num_paths, 1))) * dist_scale if use_random_dist else dist_scale
    
    normal_max_angle = torch.tensor(np.radians(179.0))
    
    for ia in range(num_interactions):
        gt_points[ia+1] = gt_points[ia] + (dir * dist)
        incident = gt_points[ia+1] - gt_points[ia]
        incident /= torch.linalg.norm(incident, dim=1, keepdim=True)
        forward = generate_random_vector(-incident, normal_max_angle)
        R = generate_rotation(forward)

        is_diffraction = (torch.rand(num_paths) <= diffraction_chance) & enable_diffraction
        diff_idx = torch.nonzero(is_diffraction).flatten()
        refl_idx = torch.nonzero(~is_diffraction).flatten()
        num_refl = refl_idx.shape[0]
        num_diff = diff_idx.shape[0]
        
        is_diff[ia+1][diff_idx] = True
        #Reflections
        if num_refl:
            right = R[:, :, 0][refl_idx]
            up = R[:, :, 1][refl_idx]
            forward = R[:, :, 2][refl_idx]

            gt_us[ia+1][refl_idx] = right
            gt_vs[ia+1][refl_idx] = up
            gt_ns[ia+1][refl_idx] = forward

            right_noise = (torch.rand((num_refl, 1)) * 2 - 1) * dist[refl_idx] * noise_scale
            up_noise = (torch.rand((num_refl, 1)) * 2 - 1) * dist[refl_idx] * noise_scale
            unopt_points[ia+1][refl_idx] = gt_points[ia+1][refl_idx] + right * right_noise + up * up_noise
            dir[refl_idx] = reflect(incident[refl_idx], forward)
        
        if num_diff:
            forward = R[:, :, 2][diff_idx]
            diff_reflected = reflect(incident[diff_idx], forward)
            R[diff_idx] = random_rotate_around_forward(R[diff_idx]) #Change Edge direction randomly
            theta = torch.rand(num_diff) * 2.0 * torch.pi
            up = R[:, :, 1][diff_idx]
            edge_noise = (torch.rand((num_diff, 1)) * 2 - 1) * dist[diff_idx] * noise_scale
            
            unopt_points[ia+1][diff_idx] = gt_points[ia+1][diff_idx] + up * edge_noise
            gt_us[ia+1][diff_idx] = up
            gt_vs[ia+1][diff_idx] = torch.zeros_like(up)
            gt_ns[ia+1][diff_idx] = up
            dir[diff_idx] = rotate_vectors(diff_reflected, up, theta)

            Debug=False
            if Debug:
                up_debug = up[0]
                diff_reflected_debug = diff_reflected[0]
                N_debug = 1000
                up_debug = up_debug.repeat(N_debug, 1)
                diff_reflected_debug = diff_reflected_debug.repeat(N_debug, 1)
                theta_debug = torch.rand(N_debug) * 2.0 * torch.pi
                dirs_diff_debug = rotate_vectors(diff_reflected_debug, up_debug, theta_debug)
                visualize_debug(dirs_diff_debug, up_debug[0], forward[0], diff_reflected[0], incident[diff_idx][0])


        dist = 0.1 + (torch.rand((num_paths, 1))) * dist_scale if use_random_dist else dist_scale

    gt_points[num_interactions + 1] = gt_points[num_interactions] + dir * dist
    unopt_points[num_interactions + 1] = gt_points[num_interactions + 1]

    return {
        "gt_points": gt_points,
        "gt_us": gt_us,
        "gt_vs": gt_vs,
        "gt_ns": gt_ns,
        "is_diff": is_diff,
        "unopt_points": unopt_points
    }

def slice_interactions(dataset, num_interactions):
    new_num_points = num_interactions + 2
    assert new_num_points <= dataset["gt_points"].shape[0]

    unopt_points = dataset["unopt_points"][0:new_num_points, ...]
    unopt_points[new_num_points-1, ...] = dataset["gt_points"][new_num_points-1, ...]
    return {
        "gt_points": dataset["gt_points"][0:new_num_points, ...],
        "gt_us": dataset["gt_us"][0:new_num_points, ...],
        "gt_vs": dataset["gt_vs"][0:new_num_points, ...],
        "gt_ns": dataset["gt_ns"][0:new_num_points, ...],
        "is_diff": dataset["is_diff"][0:new_num_points, ...],
        "unopt_points": unopt_points
    }