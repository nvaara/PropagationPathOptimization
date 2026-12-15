import dataset
from trainer import  ProposedTrainer, MinPathTracerTrainer, PathLengthTrainer, ImageMethodTrainer
import torch
import matplotlib.pyplot as plt
import numpy as np

def eval_for_interactions(dataset_full, num_interactions, num_iterations=50, ax=None, linestyle=None):
    sliced_dataset = dataset.slice_interactions(dataset_full, num_interactions)
    trainer = ProposedTrainer(sliced_dataset)
    angle_errors, dist_errors, opt_points = trainer.run(num_iterations=num_iterations)
    gt_angle_errors_refl, gt_dist_errors_refl = trainer.evaluate_current_iteration(sliced_dataset["gt_points"], sliced_dataset["unopt_points"], sliced_dataset["gt_ns"])
    x_axis = torch.arange(num_iterations + 1).cpu().numpy()
    if ax:
        ax.plot(x_axis, np.concatenate((np.array([gt_angle_errors_refl.mean().item()]), angle_errors.mean(dim=1).cpu().numpy().flatten())), label=f"{num_interactions} Interactions", linestyle=linestyle)


if __name__ == "__main__":
    dataset_refl = torch.load("refl_dataset.pt", map_location="cuda", weights_only=True)
    dataset_diff = torch.load("diff_dataset.pt", map_location="cuda", weights_only=True)
    num_iterations = 10

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    #Reflections
    print("Evaluating reflections")
    linestyles_only = [
        '-', 
        '--', 
        ':', 
        '-.', 
        (0, (6, 2, 1, 2, 1, 2, 6, 2))
    ]
    fig, ax = plt.subplots(figsize=(6, 5))
    for i in range(5):
        eval_for_interactions(dataset_refl, num_interactions=2 + i * 2, num_iterations=num_iterations, ax=ax, linestyle=linestyles_only[i])
    ax.set_title("Reflection Accuracy", fontsize=17)
    ax.set_xlabel("Iteration", fontsize=17)
    ax.set_ylabel("Mean $\\theta_{err} (\\degree)$", fontsize=17)
    ax.tick_params(axis='x', labelsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.grid()
    plt.legend(fontsize=15)
    plt.show()
    fig.savefig("performance_refl.pdf")
    plt.close()

    #Diffractions
    print("Evaluating diffractions")
    fig, ax = plt.subplots(figsize=(6, 5))
    for i in range(5):
        eval_for_interactions(dataset_diff, num_interactions=2 + i * 2, num_iterations=num_iterations, ax=ax, linestyle=linestyles_only[i])

    ax.set_title("Diffraction Accuracy", fontsize=17)
    ax.set_xlabel("Iteration", fontsize=17)
    ax.set_ylabel("Mean $\\theta_{err} (\\degree)$", fontsize=17)
    ax.tick_params(axis='x', labelsize=15)
    ax.tick_params(axis='y', labelsize=15)
    ax.grid()
    plt.legend(fontsize=15)
    plt.show()
    fig.savefig("performance_diff.pdf")
    plt.close()

    #x_axis = torch.arange(num_iterations + 1).cpu().numpy()
    #plt.plot(x_axis, np.concatenate((np.array([gt_angle_errors_refl.mean().item()]), angle_errors.mean(dim=1).cpu().numpy().flatten())))
    #plt.show()
    #print(angle_errors.shape)
    #print(angle_errors[])
    
