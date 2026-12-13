
from pathlib import Path
import argparse
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import random
import pandas as pd

from scipy.io import loadmat, savemat
from torch.utils.data import DataLoader
from tqdm import tqdm


#%% Configuration

torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=4, sci_mode=False)

seeds = [42, 43, 44, 45, 46]

learning_rate = 0.001
batch_size = 256
max_epochs = 300
patience = 30

results = []
histories = []


#%% Load Session Data

# Session R894-2025-09-08
# LO: 26998 time bins x 159 neurons

parser = argparse.ArgumentParser()
parser.add_argument('--architecture', choices=['linear','shallow','deep'], default='shallow')
parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1]/'data'/'R894-2025-09-08_QLO.mat')
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'generated')
args = parser.parse_args()
session_path = args.data
args.output.mkdir(parents=True, exist_ok=True)
print("Loading neural data...", flush=True)

session = loadmat(session_path)
Q = torch.as_tensor(
    session["R894_2025_09_08_LO"],
    dtype=torch.float64
)
if Q.shape != (26998, 159):
    raise ValueError(
        f"Expected (26998, 159), got {Q.shape}"
    )
if not torch.isfinite(Q).all():
    raise ValueError("Matrix contains NaN or infinite values.")
print("Neural data loaded.", flush=True)


#%% Chronological 80/10/10 Split

train_end = 21598
val_end = train_end + 2700
raw_train = Q[:train_end]

# Normalize using training statistics only
training_mean = raw_train.mean(dim=0)
training_std = raw_train.std(dim=0)
training_std[training_std == 0] = 1.0
X_all = (Q - training_mean) / training_std
X_train = X_all[:train_end]
X_val = X_all[train_end:val_end]
X_test = X_all[val_end:]
print(X_train.shape, X_val.shape, X_test.shape)


#%% Training-Mean Baseline

with torch.no_grad():
    for name, X in [
        ("Training", X_train),
        ("Validation", X_val),
        ("Test", X_test)
    ]:
        X_hat = torch.zeros_like(X)
        baseline_mse = (X - X_hat).square().mean().item()
        baseline_mae = (X - X_hat).abs().mean().item()

        print(f"\n{name} Mean Baseline Results")
        print("-" * 40)
        print(f"MSE: {baseline_mse:.4f}")
        print(f"MAE: {baseline_mae:.4f}")
        print("Global Pearson r: Undefined")
        print("Mean per-neuron r: Undefined")
        print("MSE reduction: 0.00%")
test_baseline_mse = X_test.square().mean().item()


#%% Pearson Correlation Function

def pearson_correlation(X, X_hat, dim=0):
    X_centered = X - X.mean(dim=dim, keepdim=True)
    X_hat_centered = (
        X_hat - X_hat.mean(dim=dim, keepdim=True)
    )
    numerator = (
        X_centered * X_hat_centered
    ).sum(dim=dim)
    denominator = torch.sqrt(
        X_centered.square().sum(dim=dim)
        * X_hat_centered.square().sum(dim=dim)
    )
    return numerator / denominator


#%% Loss Functions

mse_loss = nn.MSELoss()
mae_loss = nn.L1Loss()

n_neurons = X_train.shape[1]

#%% Independent Training Runs

for seed in seeds:
    print("\n" + "=" * 60)
    print(f"TRAINING WITH SEED {seed}")
    print("=" * 60)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Shallow architecture preserved; linear and deep reconstructed from report.
    if args.architecture == 'linear':
        encoder = nn.Sequential(nn.Linear(n_neurons, 2))
        decoder = nn.Sequential(nn.Linear(2, n_neurons))
    elif args.architecture == 'shallow':
        encoder = nn.Sequential(nn.Linear(n_neurons, 64), nn.ReLU(), nn.Linear(64, 2))
        decoder = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, n_neurons))
    else:
        encoder = nn.Sequential(nn.Linear(n_neurons, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))
        decoder = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, n_neurons))

    model = nn.Sequential(encoder, decoder)

    # Initialize new optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Reproducible minibatch shuffling
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_batches = DataLoader(
        X_train,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    # Reset training history and early stopping
    best_val_mse = float("inf")
    best_state = deepcopy(model.state_dict())

    train_history = []
    val_history = []

    best_epoch = 0
    epochs_without_improvement = 0

    print("Training samples:", len(train_batches.dataset))
    print("Updates per epoch:", len(train_batches))


    #%% Training Loop
    for epoch in tqdm(
        range(max_epochs),
        desc=f"Training seed {seed}"
    ):

        model.train()
        for batch in train_batches:
            optimizer.zero_grad()
            predictions = model(batch)
            loss = mse_loss(predictions, batch)
            loss.backward()
            optimizer.step()
        model.eval()

        with torch.no_grad():
            train_mse = mse_loss(
                model(X_train), X_train
            ).item()
            val_mse = mse_loss(
                model(X_val), X_val
            ).item()

        train_history.append(train_mse)
        val_history.append(val_mse)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{max_epochs} | "
                f"Train MSE = {train_mse:.4f} | "
                f"Val MSE = {val_mse:.4f}",
                flush=True
            )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = deepcopy(model.state_dict())

            best_epoch = epoch + 1
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}"
            )
            break
    # Restore best validation model
    model.load_state_dict(best_state)
    model.eval()
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation MSE: {best_val_mse:.4f}")


    #%% Save Learning Curves
    histories.append({
        "Seed": seed,
        "Training": train_history.copy(),
        "Validation": val_history.copy(),
        "Best_Epoch": best_epoch
    })

    #%% Reconstruction Evaluation
    with torch.no_grad():
        for name, X in [
            ("Training", X_train),
            ("Validation", X_val),
            ("Test", X_test)
        ]:
            X_hat = model(X)
            # Reconstruction errors
            mse = mse_loss(X_hat, X).item()
            mae = mae_loss(X_hat, X).item()
            # Global Pearson correlation
            global_r = pearson_correlation(
                X.flatten(),
                X_hat.flatten()
            ).item()
            # Per-neuron Pearson correlation
            neuron_r = pearson_correlation(
                X, X_hat, dim=0
            )
            mean_r = torch.nanmean(neuron_r).item()
            valid_neurons = (
                torch.isfinite(neuron_r).sum().item()
            )
            # Training-mean baseline
            baseline_mse = X.square().mean().item()
            improvement = 100 * (
                1 - mse / baseline_mse
            )
            print(f"\nSeed {seed} | {name} Results")
            print("-" * 40)

            print(f"Reconstruction MSE: {mse:.4f}")
            print(f"Reconstruction MAE: {mae:.4f}")
            print(f"Global Pearson r: {global_r:.4f}")
            print(f"Mean per-neuron r: {mean_r:.4f}")
            print(f"Baseline MSE: {baseline_mse:.4f}")
            print(f"MSE reduction: {improvement:.2f}%")
            print(
                f"Valid neuron correlations: "
                f"{valid_neurons}/{X.shape[1]}"
            )
            # Store results for this seed and data split
            results.append({
                "Seed": seed,
                "Split": name,
                "MSE": mse,
                "MAE": mae,
                "Global_Pearson": global_r,
                "Mean_Neuron_Pearson": mean_r,
                "Baseline_MSE": baseline_mse,
                "MSE_Reduction": improvement,
                "Valid_Neurons": valid_neurons,
                "Best_Epoch": best_epoch
            })

    #%% Export Embedding for Each Seed
    with torch.no_grad():
        Z_all = encoder(X_all).cpu().numpy()
    output_path = args.output / f"R894-2025-09-08_LO_AE_{args.architecture}_seed{seed}.mat"
    savemat(output_path, {"Z_all": Z_all})
    print(f"Saved embedding to {output_path}")

#%% Aggregate Results Across Seeds
results_df = pd.DataFrame(results)
metrics = [
    "MSE",
    "MAE",
    "Global_Pearson",
    "Mean_Neuron_Pearson",
    "MSE_Reduction"
]
summary = results_df.groupby("Split")[metrics].agg(
    ["mean", "std"]
)
print("\n" + "=" * 60)
print("FINAL RESULTS: MEAN +/- SD ACROSS SEEDS")
print("=" * 60)
for split in ["Training", "Validation", "Test"]:
    split_results = results_df[
        results_df["Split"] == split
    ]
    print(f"\n{split} Results")
    print("-" * 40)
    for metric in metrics:
        mean = split_results[metric].mean()
        sd = split_results[metric].std(ddof=1)

        print(f"{metric}: {mean:.6f} +/- {sd:.6f}")

#%% Save Results
results_df.to_csv(
    args.output / f"LO_AE_{args.architecture}_seed_results.csv",
    index=False
)
summary.to_csv(
    args.output / f"LO_AE_{args.architecture}_summary.csv"
)
print("\nResults saved.")

#%% Plot Learning Curves Across Seeds
plt.figure(figsize=(8, 5))
for history in histories:
    epochs = range(
        1, len(history["Training"]) + 1
    )
    plt.plot(
        epochs,
        history["Training"],
        color="tab:blue",
        alpha=0.4
    )
    plt.plot(
        epochs,
        history["Validation"],
        color="tab:orange",
        alpha=0.4
    )
# Legend
plt.plot([], [], color="tab:blue", label="Training MSE")
plt.plot([], [], color="tab:orange", label="Validation MSE")

plt.xlabel("Epoch")
plt.ylabel("Reconstruction MSE")
plt.title(f"{args.architecture.title()} Autoencoder Learning Curves Across Seeds")
plt.legend()
plt.tight_layout()
plt.savefig(args.output / f"{args.architecture}_learning_curves.png", dpi=200)
plt.close()