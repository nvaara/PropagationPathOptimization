import torch
from abc import ABC, abstractmethod
from typing import final
import torch
from dataset import reflect

class Trainer(ABC):
    def __init__(self, dataset) -> None:
        super().__init__()
        self._dataset = dataset
        self._num_ia = dataset["gt_points"].shape[0] - 2 #Remove tx and rx point

    @staticmethod
    @final
    def stabilize(src, point, step, dst, u, v, shift=0.0001):
        src_d = src - point + step
        dst_d = dst - point + step
        same_point_src = torch.sum(src_d * src_d, dim=1, keepdim=True) < 1e-7
        same_point_dst = torch.sum(dst_d * dst_d, dim=1, keepdim=True) < 1e-7
        same_pts = torch.logical_or(same_point_src, same_point_dst).to(dtype=torch.float)
        return step + same_pts * (u + shift + v + shift)

    @final
    def get_path_distances(self, interactions):
        total_dist = torch.zeros((interactions.shape[1], 1))
        for i in range(self.num_ia + 1):
            ia_idx = i+1
            prev = interactions[ia_idx - 1]
            curr = interactions[ia_idx]
            total_dist += torch.linalg.norm(curr - prev, axis=-1, keepdim=True)
        return total_dist


    @final
    def run(self, num_iterations):
        gt_points = self._dataset["gt_points"].clone()
        unoptimized_paths = self._dataset["unopt_points"].clone()
        us, vs, ns, is_diff = self._dataset["gt_us"].clone(), self._dataset["gt_vs"].clone(), self._dataset["gt_ns"].clone(), self._dataset["is_diff"].clone()
        num_paths = gt_points.shape[1]
        angle_errors_degrees = torch.zeros((num_iterations, num_paths, 1))
        dist_errors_meters = torch.zeros((num_iterations, num_paths, 1))
        for i in range(num_iterations):
            movement = self.optimize(unoptimized_paths, us, vs, ns, is_diff)
            unoptimized_paths += movement
            angle_errors_degrees[i], dist_errors_meters[i] = self.evaluate_current_iteration(gt_points, unoptimized_paths, ns)
        
        return angle_errors_degrees, dist_errors_meters, unoptimized_paths
    
    @final
    def evaluate_current_iteration(self, gt_points, pos, normals):
        path_angle_error = torch.zeros((self.num_ia, pos.shape[1], 1))
        path_dist_error = torch.zeros((self.num_ia, pos.shape[1], 1))

        for i in range(self.num_ia):
            ia_idx = i+1
            p = pos[ia_idx] - pos[ia_idx-1]
            n = pos[ia_idx] - pos[ia_idx+1]
            p_n = p / (torch.linalg.norm(p, axis=-1, keepdim=True))
            n_n = n / (torch.linalg.norm(n, axis=-1, keepdim=True))
            normal = normals[ia_idx]

            angle_incident = torch.abs(torch.sum(p_n * normal, dim=1, keepdim=True))
            angle_deflect = torch.abs(torch.sum(n_n * normal, dim=1, keepdim=True))
            path_angle_error[i] = torch.rad2deg(torch.abs(torch.acos(angle_deflect) - torch.acos(angle_incident)))
            path_dist_error[i] = torch.linalg.norm(pos[ia_idx] - gt_points[ia_idx], dim=-1, keepdim=True)
        
        return path_angle_error.mean(dim=0), path_dist_error.mean(dim=0)

    @abstractmethod
    def optimize(self, pos, us, vs, ns, is_diff):
        pass

    @property
    def num_ia(self):
        return self._num_ia


class ProposedTrainer(Trainer):
    def __init__(self, dataset) -> None:
        super().__init__(dataset)

    @final
    def optimize(self, pos, us, vs, ns, is_diff):
        movement = torch.zeros_like(pos)
        for i in range(self.num_ia):
            ia_idx = i+1

            u = us[ia_idx]
            v = vs[ia_idx]
            p = pos[ia_idx]

            src = pos[ia_idx - 1] + movement[ia_idx - 1]
            dst = pos[ia_idx + 1]

            TP = dst - p
            SP = src - p

            su = torch.sum(SP * u, dim=1, keepdim=True)
            tu = torch.sum(TP * u, dim=1, keepdim=True)
            sv = torch.sum(SP * v, dim=1, keepdim=True)
            tv = torch.sum(TP * v, dim=1, keepdim=True)

            perp_s = torch.linalg.norm(SP - torch.sum(SP * u, dim=1, keepdim=True) * u - torch.sum(SP * v, dim=1, keepdim=True) * v, dim=1, keepdim=True)
            perp_t = torch.linalg.norm(TP - torch.sum(TP * u, dim=1, keepdim=True) * u - torch.sum(TP * v, dim=1, keepdim=True) * v, dim=1, keepdim=True)
            
            Pu = (su * perp_t + tu * perp_s) / (perp_s + perp_t)
            Pv = (sv * perp_t + tv * perp_s) / (perp_s + perp_t)
            
            offset = Pu * u + v * Pv
            movement[ia_idx] = self.stabilize(src, p, offset, dst, u, v)
        
        return movement.detach()

class MinPathTracerTrainer(Trainer):
    def __init__(self, dataset, step_size=0.01) -> None:
        super().__init__(dataset)
        self._step_size = step_size

    @staticmethod
    def grad(src, pk, dst, u, v, n):
        s = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1).requires_grad_(True)
        t = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1).requires_grad_(True)
        p = pk + s * u + t * v

        incident = p - src
        reflected = dst - p
        gamma = torch.linalg.norm(incident, axis=-1, keepdim=True) / torch.linalg.norm(reflected, axis=-1, keepdim=True)
        I_rk = gamma * reflected - reflect(incident, n)
        loss = torch.sum(torch.sum(I_rk * I_rk, dim=1, keepdim=True))
        loss.backward()
        return s.grad, t.grad

    @staticmethod
    def grad_diff(src, pk, dst, e):
        s = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1).requires_grad_(True)
        p = pk + s * e

        incident = p - src
        diffracted = dst - p
        i = torch.sum(incident * e, dim=1, keepdim=True) / torch.linalg.norm(incident, dim=1, keepdim=True)
        d = torch.sum(diffracted * e, dim=1, keepdim=True) / torch.linalg.norm(diffracted, dim=1, keepdim=True)
        loss = torch.sum((i - d)**2)
        loss.backward()
        return s.grad

    @final
    def optimize(self, pos, us, vs, ns, is_diff):
        movement = torch.zeros_like(pos)
        for i in range(self.num_ia):
            ia_idx = i+1
            u = us[ia_idx]
            v = vs[ia_idx]
            n = ns[ia_idx]
            pk = pos[ia_idx]
            src = pos[ia_idx - 1] + movement[ia_idx - 1]
            dst = pos[ia_idx + 1]

            diff_idx = torch.nonzero(is_diff[ia_idx]).flatten()
            refl_idx = torch.nonzero(~is_diff[ia_idx]).flatten()
            grad_s = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1)
            grad_t = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1)
            grad_s[refl_idx], grad_t[refl_idx] = self.grad(src[refl_idx], pk[refl_idx], dst[refl_idx], u[refl_idx], v[refl_idx], n[refl_idx])
            grad_s[diff_idx] = self.grad_diff(src[diff_idx], pk[diff_idx], dst[diff_idx], n[diff_idx])
            
            movement[ia_idx] = self._step_size * (u * -grad_s + v * -grad_t)
            
        return movement.detach()
    
class PathLengthTrainer(Trainer):
    def __init__(self, dataset, step_size=0.01) -> None:
        super().__init__(dataset)
        self._step_size = step_size
    
    @staticmethod
    def grad(prev, pk, next, us, vs, ns):
        s = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1).requires_grad_(True)
        t = torch.tensor([0.0], device=pk.device).repeat(pk.shape[0], 1).requires_grad_(True)
        p = pk + s * us + t * vs
        length = torch.linalg.norm(next - p, dim=1, keepdim=True) + torch.linalg.norm(prev - p, dim=1, keepdim=True)
        loss = torch.sum(length**2)
        loss.backward()
        return s.grad, t.grad
    
    @final
    def optimize(self, pos, us, vs, ns, is_diff):
        movement = torch.zeros_like(pos)
        for i in range(self.num_ia):
            ia_idx = i+1
            u = us[ia_idx]
            v = vs[ia_idx]
            n = ns[ia_idx]
            pk = pos[ia_idx]
            src = pos[ia_idx - 1] + movement[ia_idx - 1]
            dst = pos[ia_idx + 1]

            grad_s, grad_t = self.grad(src, pk, dst, u, v, n)
            movement[ia_idx] = self._step_size * (u * -grad_s + v * -grad_t)
            
        return movement.detach()

class ImageMethodTrainer(Trainer):
    def __init__(self, dataset) -> None:
        super().__init__(dataset)
    
    def _image_forward(self, pos, us, vs, ns):
        images = pos.clone()
        for i in range(self.num_ia):
            ia_idx = i+1
            n = ns[ia_idx]
            pk = pos[ia_idx]
            src_img = images[ia_idx - 1]
            images[ia_idx] = src_img - 2.0 * torch.sum((src_img - pk) * n, dim=1, keepdim=True) * n
        return images

    def _image_backward(self, pos, us, vs, ns, images):
        points = pos.clone()
        for i in reversed(range(self.num_ia)):
            ia_idx = i+1
            u = us[ia_idx]
            v = vs[ia_idx]
            n = ns[ia_idx]
            pk = pos[ia_idx]
            dst = points[ia_idx + 1]
            img = images[ia_idx]
            num = torch.sum((pk - dst) * n, dim=1, keepdim=True)
            denom = torch.sum((dst - img) * n, dim=1, keepdim=True)

            points[ia_idx] = dst + num / denom * (dst - img)
        return points

    @final
    def optimize(self, pos, us, vs, ns, is_diff):
        if is_diff.any():
            raise Exception("Image method does not support diffractions.")

        images = self._image_forward(pos, us, vs, ns)
        points = self._image_backward(pos, us, vs, ns, images)
        return points - pos