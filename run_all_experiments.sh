#!/bin/bash

# FedPAC Comprehensive Experiment Runner

# Configuration
ROUNDS=20  
EPOCHS=10
CLIENTS=10
RUNS=3
LEARNING_RATE=0.01
CENTROID_START=5

# Create results directory
mkdir -p results/experiments/fedpac

echo "Starting FedPAC Experiments..."
echo "================================"
echo "Configuration:"
echo "- Rounds: $ROUNDS"
echo "- Local epochs: $EPOCHS"
echo "- Clients: $CLIENTS"
echo "- Runs per experiment: $RUNS"
echo "================================"

# Function to run experiment
run_experiment() {
    local dataset=$1
    local partitioning=$2
    local extra_args=$3
    
    echo ""
    echo "Running: $dataset - $partitioning $extra_args"
    echo "-----------------------------------"
    
    python main.py \
        --method fedpac \
        --dataset $dataset \
        --partitioning $partitioning \
        --num_clients $CLIENTS \
        --rounds $ROUNDS \
        --epochs $EPOCHS \
        --learning_rate $LEARNING_RATE \
        --centroid_start_round $CENTROID_START \
        --runs $RUNS \
        $extra_args
}

# 1. MNIST Experiments
echo ""
echo "=== MNIST EXPERIMENTS ==="

# Homogeneous (IID)
run_experiment "mnist" "iid" ""

# Label Quantity
run_experiment "mnist" "label_quantity" "--labels_per_client 1"
run_experiment "mnist" "label_quantity" "--labels_per_client 2"
run_experiment "mnist" "label_quantity" "--labels_per_client 3"

# Dirichlet
run_experiment "mnist" "dirichlet" "--alpha 0.5"

# 2. Fashion-MNIST Experiments
echo ""
echo "=== FASHION-MNIST EXPERIMENTS ==="

# Homogeneous (IID)
run_experiment "fmnist" "iid" ""

# Label Quantity
run_experiment "fmnist" "label_quantity" "--labels_per_client 1"
run_experiment "fmnist" "label_quantity" "--labels_per_client 2"
run_experiment "fmnist" "label_quantity" "--labels_per_client 3"

# Dirichlet
run_experiment "fmnist" "dirichlet" "--alpha 0.5"

# 3. CIFAR-10 Experiments
echo ""
echo "=== CIFAR-10 EXPERIMENTS ==="

# Homogeneous (IID)
run_experiment "cifar10" "iid" ""

# Label Quantity
run_experiment "cifar10" "label_quantity" "--labels_per_client 1"
run_experiment "cifar10" "label_quantity" "--labels_per_client 2"
run_experiment "cifar10" "label_quantity" "--labels_per_client 3"

# Dirichlet
run_experiment "cifar10" "dirichlet" "--alpha 0.5"

echo ""
echo "================================"
echo "All experiments completed!"
echo "Results saved in: results/"
echo "================================"