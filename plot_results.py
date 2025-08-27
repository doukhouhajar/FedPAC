import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def read_results(results_dir, dataset, partition_type, partition_params=None):
    """Read results from CSV files and return averaged accuracy per round."""
    base_path = Path(results_dir) / "experiments" / "fedpac" / dataset
    
    # Determine the subdirectory based on partition type
    if partition_type == "iid":
        subdir = "homogeneous_partition"
    elif partition_type == "label_quantity":
        subdir = f"label_distribution/label_quantity/C{partition_params['labels_per_client']}"
    elif partition_type == "dirichlet":
        subdir = f"label_distribution/dirichlet/alpha{partition_params['alpha']}"
    else:
        raise ValueError(f"Unknown partition type: {partition_type}")
    
    metrics_dir = base_path / subdir / "metrics"
    
    # Find all CSV files for this configuration
    pattern = f"rounds*_epochs*"
    if partition_params:
        for key, value in partition_params.items():
            pattern += f"_{key}{value}"
    pattern += "_run*.csv"
    
    csv_files = list(metrics_dir.glob(pattern))
    
    if not csv_files:
        print(f"Warning: No files found in {metrics_dir} with pattern {pattern}")
        return None, None
    
    # Read all runs and average
    all_accuracies = []
    
    for csv_file in csv_files:
        rounds = []
        accuracies = []
        
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rounds.append(int(row['Round']))
                accuracies.append(float(row['Accuracy']))
        
        all_accuracies.append(accuracies)
    
    # Average across runs
    avg_accuracies = np.mean(all_accuracies, axis=0)
    std_accuracies = np.std(all_accuracies, axis=0)
    
    return rounds, avg_accuracies, std_accuracies


def plot_dataset_results(dataset, results_dir="results", save_dir="plots"):
    """Plot results for a single dataset with all partition strategies."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot configurations
    configs = [
        ("iid", None, "Homogeneous (IID)", '-'),
        ("label_quantity", {"labels_per_client": 1}, "Label Quantity (C=1)", '--'),
        ("label_quantity", {"labels_per_client": 2}, "Label Quantity (C=2)", '--'),
        ("label_quantity", {"labels_per_client": 3}, "Label Quantity (C=3)", '--'),
        ("dirichlet", {"alpha": 0.5}, "Dirichlet (α=0.5)", ':'),
    ]
    
    for partition_type, params, label, linestyle in configs:
        rounds, avg_acc, std_acc = read_results(results_dir, dataset, partition_type, params)
        
        if rounds is not None:
            ax.plot(rounds, avg_acc, label=label, linewidth=2, linestyle=linestyle, marker='o', markersize=4)
            # Add confidence intervals
            ax.fill_between(rounds, avg_acc - std_acc, avg_acc + std_acc, alpha=0.2)
    
    ax.set_xlabel('Communication Round', fontsize=12)
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title(f'FedPAC - {dataset.upper()} Test Accuracy vs. Communication Rounds', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(rounds) if rounds else 20)
    ax.set_ylim(0, 1.0)
    
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/fedpac_{dataset}_accuracy.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/fedpac_{dataset}_accuracy.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved plot for {dataset} to {save_dir}/")


def plot_comparison_all_datasets(results_dir="results", save_dir="plots"):
    """Create a subplot figure comparing all datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    datasets = ["mnist", "fmnist", "cifar10"]
    dataset_names = ["MNIST", "Fashion-MNIST", "CIFAR-10"]
    
    configs = [
        ("iid", None, "Homogeneous", '-'),
        ("label_quantity", {"labels_per_client": 1}, "C=1", '--'),
        ("label_quantity", {"labels_per_client": 2}, "C=2", '--'),
        ("label_quantity", {"labels_per_client": 3}, "C=3", '--'),
        ("dirichlet", {"alpha": 0.5}, "Dir(0.5)", ':'),
    ]
    
    for idx, (dataset, dataset_name) in enumerate(zip(datasets, dataset_names)):
        ax = axes[idx]
        
        for partition_type, params, label, linestyle in configs:
            rounds, avg_acc, std_acc = read_results(results_dir, dataset, partition_type, params)
            
            if rounds is not None:
                ax.plot(rounds, avg_acc, label=label, linewidth=2, linestyle=linestyle, marker='o', markersize=3)
                ax.fill_between(rounds, avg_acc - std_acc, avg_acc + std_acc, alpha=0.15)
        
        ax.set_xlabel('Communication Round', fontsize=11)
        if idx == 0:
            ax.set_ylabel('Test Accuracy', fontsize=11)
        ax.set_title(f'{dataset_name}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 1.0)
        
        if idx == 2:  # Only show legend on last subplot
            ax.legend(loc='lower right', fontsize=9)
    
    plt.suptitle('FedPAC Performance Across Different Data Partitions', fontsize=14, y=1.02)
    plt.tight_layout()
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/fedpac_all_datasets_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/fedpac_all_datasets_comparison.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved comparison plot to {save_dir}/")


def create_summary_table(results_dir="results", save_dir="plots"):
    """Create a summary table of final accuracies."""
    datasets = ["mnist", "fmnist", "cifar10"]
    configs = [
        ("iid", None, "IID"),
        ("label_quantity", {"labels_per_client": 1}, "C=1"),
        ("label_quantity", {"labels_per_client": 2}, "C=2"),
        ("label_quantity", {"labels_per_client": 3}, "C=3"),
        ("dirichlet", {"alpha": 0.5}, "Dir(0.5)"),
    ]
    
    # Create summary table
    summary = "FedPAC Final Accuracy Summary (Round 20)\n"
    summary += "=" * 60 + "\n"
    summary += f"{'Partition':<15} {'MNIST':<15} {'Fashion-MNIST':<15} {'CIFAR-10':<15}\n"
    summary += "-" * 60 + "\n"
    
    for partition_type, params, label in configs:
        row = f"{label:<15}"
        
        for dataset in datasets:
            rounds, avg_acc, std_acc = read_results(results_dir, dataset, partition_type, params)
            if rounds is not None and len(avg_acc) > 0:
                final_acc = avg_acc[-1]
                final_std = std_acc[-1]
                row += f"{final_acc:.3f}±{final_std:.3f}".ljust(15)
            else:
                row += "N/A".ljust(15)
        
        summary += row + "\n"
    
    summary += "=" * 60 + "\n"
    
    # Save summary
    os.makedirs(save_dir, exist_ok=True)
    with open(f"{save_dir}/fedpac_summary.txt", 'w') as f:
        f.write(summary)
    
    print("\n" + summary)
    print(f"Saved summary to {save_dir}/fedpac_summary.txt")


if __name__ == "__main__":
    # Plot individual dataset results
    for dataset in ["mnist", "fmnist", "cifar10"]:
        plot_dataset_results(dataset)
    
    # Create comparison plot
    plot_comparison_all_datasets()
    
    # Create summary table
    create_summary_table()