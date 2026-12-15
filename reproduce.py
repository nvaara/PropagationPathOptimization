import torch
from trainer import MinPathTracerTrainer, PathLengthTrainer, ProposedTrainer, ImageMethodTrainer
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

def get_pl(pts):
    num_path_pts = pts.shape[0]
    num_paths = pts.shape[1]
    pl = torch.zeros((num_paths, 1), device=pts.device)
    for i in range(1, num_path_pts):
        prev = pts[i-1]
        curr = pts[i]
        pl += torch.linalg.norm(curr - prev, dim=-1, keepdim=True)
    return pl

def run_method(name, trainer, iterations, gt_points, latex_mode):
    angle_errors, dist_errors, opt_points = trainer.run(iterations)
    pl_gt = get_pl(gt_points)
    pl_opt = get_pl(opt_points)
    L_err = (torch.abs(pl_opt - pl_gt) / pl_gt).mean() * 100.0
    L_err_max = torch.max(torch.abs(pl_opt - pl_gt) / pl_gt) * 100.0
    if latex_mode:
        print (f"{name} & {angle_errors[-1].mean():.2e} & {torch.max(angle_errors[-1]):.2e} & {dist_errors[-1].mean():.2e} & {torch.max(dist_errors[-1]):.2e} & {L_err:.2e} & {L_err_max:.2e} \\\\")
    else:
        print(f"{name}:\t\t|     {angle_errors[-1].mean():.2e}     |    {torch.max(angle_errors[-1]):.2e}     |      {dist_errors[-1].mean():.2e}       |      {torch.max(dist_errors[-1]):.2e}      |        {L_err:.2e}        |     {L_err_max:.2e} ")
    return angle_errors, dist_errors

if __name__ == "__main__":
    dataset_refl = torch.load("refl_dataset.pt", map_location="cuda", weights_only=True)
    dataset_diff = torch.load("diff_dataset.pt", map_location="cuda", weights_only=True)
    
    img_trainer_refl = ImageMethodTrainer(dataset_refl)
    mpt_trainer_refl = MinPathTracerTrainer(dataset_refl, step_size=0.001)
    plm_trainer_refl = PathLengthTrainer(dataset_refl, step_size=0.02)
    prp_trainer_refl = ProposedTrainer(dataset_refl)
    
    mpt_trainer_diff = MinPathTracerTrainer(dataset_diff, step_size=0.03)
    plm_trainer_diff = PathLengthTrainer(dataset_diff, step_size=0.02)
    prp_trainer_diff = ProposedTrainer(dataset_diff)

    img_method_iterations=1
    iterations = 1000
    latex_mode = False
    print("----------------------------------------------------------------------------------------------------------------------------------------------")
    print("Reflections\t| Mean Angle Error | Max Angle Error | Mean Distance Error | Max Distance Error | Mean Path Length Error | Max Path Length Error")
    print("----------------------------------------------------------------------------------------------------------------------------------------------")
    run_method("Image", img_trainer_refl, img_method_iterations, dataset_refl["gt_points"], latex_mode)
    angle_errors_mpt_refl, dist_errors_mpt_refl = run_method("MPT", mpt_trainer_refl, iterations, dataset_refl["gt_points"], latex_mode)
    angle_errors_plm_refl, dist_errors_plm_refl = run_method("PLM", plm_trainer_refl, iterations, dataset_refl["gt_points"], latex_mode)
    angle_errors_prp_refl, dist_errors_prp_refl = run_method("Ours", prp_trainer_refl, iterations, dataset_refl["gt_points"], latex_mode)    
    print("----------------------------------------------------------------------------------------------------------------------------------------------")
    print("Diffractions\t| Mean Angle Error | Max Angle Error | Mean Distance Error | Max Distance Error | Mean Path Length Error | Max Path Length Error")
    print("----------------------------------------------------------------------------------------------------------------------------------------------")
    angle_errors_mpt_diff, dist_errors_mpt_diff = run_method("MPT", mpt_trainer_diff, iterations, dataset_diff["gt_points"], latex_mode)
    angle_errors_plm_diff, dist_errors_plm_diff = run_method("PLM", plm_trainer_diff, iterations, dataset_diff["gt_points"], latex_mode)
    angle_errors_prp_diff, dist_errors_prp_diff = run_method("Ours", prp_trainer_diff, iterations, dataset_diff["gt_points"], latex_mode)

    last_ref_refl = torch.min(angle_errors_mpt_refl.mean(dim=1))
    last_plm_refl = torch.min(angle_errors_plm_refl.mean(dim=1))
    comp_refl = angle_errors_prp_refl.mean(dim=1)
    refl_res = torch.where(torch.logical_and(comp_refl < last_ref_refl, comp_refl < last_plm_refl))[0][0]

    last_ref_diff = torch.min(angle_errors_mpt_diff.mean(dim=1).flatten())
    last_plm_diff = torch.min(angle_errors_plm_diff.mean(dim=1).flatten())
    comp_diff = angle_errors_prp_diff.mean(dim=1)
    diff_res = torch.where(torch.logical_and(comp_diff < last_ref_diff, comp_diff < last_plm_diff))[0][0]

    pl_gt_refl = get_pl(dataset_refl["gt_points"]).mean()
    pl_gt_diff = get_pl(dataset_diff["gt_points"]).mean()
    print("----------------------------------------------------------------------------------------------------------------------------------------------")
    print(f"Iteration outperforming baselines, Reflections: {refl_res.item()}, Diffractions: {diff_res.item()}")
    print(f"Path Length | Reflection Mean: {pl_gt_refl:.2e} | Diffraction Mean: {pl_gt_diff:.2e}")
    #Plot
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    gt_angle_errors_refl, gt_dist_errors_refl = prp_trainer_refl.evaluate_current_iteration(dataset_refl["gt_points"], dataset_refl["unopt_points"], dataset_refl["gt_ns"])
    gt_angle_errors_diff, gt_dist_errors_diff = prp_trainer_diff.evaluate_current_iteration(dataset_diff["gt_points"], dataset_diff["unopt_points"], dataset_diff["gt_ns"])
    x_axis = torch.arange(angle_errors_prp_refl.shape[0] + 1).cpu().numpy()
    x_axis_paths = torch.arange(angle_errors_prp_refl.shape[1]).cpu().numpy()

    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    ax1, ax2, ax3, ax4 = axs.flatten()
    ax1.axhline(gt_angle_errors_refl.mean().item(), color='red', linestyle='--', linewidth=2)
    ax1.plot(x_axis, np.concatenate((np.array([gt_angle_errors_refl.mean().item()]), angle_errors_mpt_refl.mean(dim=1).cpu().numpy().flatten())), linestyle="dotted")
    ax1.plot(x_axis, np.concatenate((np.array([gt_angle_errors_refl.mean().item()]), angle_errors_plm_refl.mean(dim=1).cpu().numpy().flatten())), linestyle="dashdot")
    ax1.plot(x_axis, np.concatenate((np.array([gt_angle_errors_refl.mean().item()]), angle_errors_prp_refl.mean(dim=1).cpu().numpy().flatten())))
    ax1.set_title("Reflections, Mean $\\theta_{err}$", fontsize=17)
    ax1.set_xlabel("Iteration", fontsize=17)
    ax1.set_ylabel("Mean $\\theta_{err} (\\degree)$", fontsize=17)
    ax1.xaxis.set_major_locator(ticker.MultipleLocator(200))
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax1.tick_params(axis='x', labelsize=15)
    ax1.tick_params(axis='y', labelsize=15)
    ax1.grid()

    ax2.plot(x_axis_paths[:250], np.sort(angle_errors_mpt_refl[-1].cpu().numpy().flatten())[-250:], label="MPT", linestyle="dotted")
    ax2.plot(x_axis_paths[:250], np.sort(angle_errors_plm_refl[-1].cpu().numpy().flatten())[-250:], label="PLM", linestyle="dashdot")
    ax2.plot(x_axis_paths[:250], np.sort(angle_errors_prp_refl[-1].cpu().numpy().flatten())[-250:], label="Ours")
    ax2.set_title("Reflections, $\\theta_{err}$", fontsize=17)
    ax2.set_xlabel("Path Index", fontsize=17)
    ax2.set_ylabel("$\\theta_{err} (\\degree)$", fontsize=17)
    ax2.xaxis.set_major_locator(ticker.MultipleLocator(50))
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax2.tick_params(axis='x', labelsize=15)
    ax2.tick_params(axis='y', labelsize=15)
    ax2.grid()

    ax3.axhline(gt_angle_errors_diff.mean().item(), color='red', linestyle='--', linewidth=2)
    ax3.plot(x_axis, np.concatenate((np.array([gt_angle_errors_diff.mean().item()]), angle_errors_mpt_diff.mean(dim=1).cpu().numpy().flatten())), linestyle="dotted")
    ax3.plot(x_axis, np.concatenate((np.array([gt_angle_errors_diff.mean().item()]), angle_errors_plm_diff.mean(dim=1).cpu().numpy().flatten())), linestyle="dashdot")
    ax3.plot(x_axis, np.concatenate((np.array([gt_angle_errors_diff.mean().item()]), angle_errors_prp_diff.mean(dim=1).cpu().numpy().flatten())))
    ax3.set_title("Diffractions, Mean $\\theta_{err}$", fontsize=17)
    ax3.set_xlabel("Iteration", fontsize=17)
    ax3.set_ylabel("Mean $\\theta_{err} (\\degree)$", fontsize=17)
    ax3.xaxis.set_major_locator(ticker.MultipleLocator(200))
    #ax3.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax3.tick_params(axis='x', labelsize=14)
    ax3.tick_params(axis='y', labelsize=14)
    ax3.grid()

    ax4.plot(x_axis_paths[:250], np.sort(angle_errors_mpt_diff[-1].cpu().numpy().flatten())[-250:], label="MPT", linestyle="dotted")
    ax4.plot(x_axis_paths[:250], np.sort(angle_errors_plm_diff[-1].cpu().numpy().flatten())[-250:], label="PLM", linestyle="dashdot")
    ax4.plot(x_axis_paths[:250], np.sort(angle_errors_prp_diff[-1].cpu().numpy().flatten())[-250:], label="Ours")
    ax4.set_title("Diffractions, $\\theta_{err}$", fontsize=17)
    ax4.set_xlabel("Path Index", fontsize=17)
    ax4.set_ylabel("$\\theta_{err} (\\degree)$", fontsize=17)
    ax4.tick_params(axis='x', labelsize=15)
    ax4.tick_params(axis='y', labelsize=15)
    ax4.xaxis.set_major_locator(ticker.MultipleLocator(50))
    ax4.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax4.grid()
    red_dashed = Line2D([0], [0], color='red', linestyle='--', linewidth=2, label='Red Dashed Line')
    handles4, labels4 = ax4.get_legend_handles_labels()
    handles4.insert(0, red_dashed)
    labels4.insert(0, 'Initial $\\theta_{err}$')
    ax4.legend(handles=handles4, labels=labels4, fontsize=13)

    plt.tight_layout()
    plt.show()
    fig.savefig("results_fixed.pdf")