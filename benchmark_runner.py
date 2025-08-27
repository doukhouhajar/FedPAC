import os
import subprocess
import time
from collections import deque
from typing import List

# Configuration
MAX_PROCESSES_AT_ONCE = 1  # Number of processes to run at once
SLEEP_BETWEEN_PROCESSES = 10  # Seconds to wait between launching processes

# Experiment parameters
rounds = 1
epochs = "1 2"
runs = 1
num_clients = 10
alpha = 0.5
segma = 0.1
similarity = 0.5
labels_per_client = "1 2 3"
learning_rate = 0.01

# Methods and datasets
methods = ["fedpac"]
datasets = ["mnist", "fmnist", "cifar10"]
partitioning = {
    "mnist": ["label_quantity", "dirichlet", "iid_noniid", "noise", "iid"],
    "fmnist": ["label_quantity", "dirichlet", "iid_noniid", "noise", "iid"],
    "cifar10": ["label_quantity", "dirichlet", "iid_noniid", "noise", "iid"],
}

# Command queue
commands: deque = deque()

for method in methods:
    for dataset in datasets:
        for part in partitioning[dataset]:
            cmd = f"python main.py --method {method} --dataset {dataset} --partitioning {part} " \
                  f"--num_clients {num_clients} --learning_rate {learning_rate} --rounds {rounds} " \
                  f"--epochs {epochs} --runs {runs}"

            if part == "label_quantity":
                cmd += f" --labels_per_client {labels_per_client}"
            elif part == "dirichlet":
                cmd += f" --alpha {alpha}"
            elif part == "iid_noniid":
                cmd += f" --similarity {similarity}"
            elif part == "noise":
                cmd += f" --segma {segma}"

            commands.append(cmd)

# Process execution
processes: List[subprocess.Popen] = []

while commands:
    # Launch processes up to MAX_PROCESSES_AT_ONCE
    while len(processes) < MAX_PROCESSES_AT_ONCE and commands:
        cmd = commands.popleft()
        print(f"\nLaunching: {cmd}")
        process = subprocess.Popen(cmd, shell=True)
        processes.append(process)
        time.sleep(SLEEP_BETWEEN_PROCESSES)

    # Clean up finished processes
    still_running = []
    for p in processes:
        retcode = p.poll()
        if retcode is None:
            still_running.append(p)
        else:
            if retcode == 0:
                print("Process finished successfully.")
            else:
                print(f"Process failed with return code {retcode}.")
    processes = still_running

print("\nAll benchmark runs completed.")
