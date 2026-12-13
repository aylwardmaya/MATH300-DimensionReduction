
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from scipy.io import loadmat, savemat
from sklearn.decomposition import PCA

torch.set_default_dtype(torch.float64)

#%% Configuration

region = "HC"  # Change to VO or HC

session_path = Path(
    f"/Users/mayaaylward/Desktop/MATLAB_2026/"
    f"matlab{region}.mat"
)

variable_name = f"matlab{region}"

#%% Load Session Data

print("Loading neural data...", flush=True)

session = loadmat(session_path)
Q = torch.as_tensor(
    session["QHC"],
    dtype=torch.float64
)

if not torch.isfinite(Q).all():
    raise ValueError("Matrix contains NaN or infinite values.")

n_samples, n_neurons = Q.shape

print(f"Region: {region}")
print(f"Time bins: {n_samples}")
print(f"Neurons: {n_neurons}")

#%% Chronological 80/10/10 split

train_end = round(0.8 * n_samples)
val_end = train_end + round(0.1 * n_samples)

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

#%% Fit PCA

print("Fitting PCA...", flush=True)

pca = PCA(
    n_components=2,
    svd_solver="full"
)

pca.fit(X_train.numpy())

print("PCA fitted successfully.")

#%% Pearson correlation function

def pearson_correlation(X, X_hat, dim=0):

    X_centered = X - X.mean(dim=dim, keepdim=True)
    X_hat_centered = X_hat - X_hat.mean(
        dim=dim, keepdim=True
    )

    numerator = (
        X_centered * X_hat_centered
    ).sum(dim=dim)

    denominator = torch.sqrt(
        X_centered.square().sum(dim=dim)
        * X_hat_centered.square().sum(dim=dim)
    )

    return numerator / denominator

#%% Evaluation Block

with torch.no_grad():

    for name, X in [
        ("Training", X_train),
        ("Validation", X_val),
        ("Test", X_test)
    ]:

        # Project onto first two principal components
        Z = pca.transform(X.numpy())

        # Reconstruct original neural dimensions
        X_hat = torch.as_tensor(
            pca.inverse_transform(Z),
            dtype=torch.float64
        )

        # Reconstruction errors
        mse = (X - X_hat).square().mean().item()
        mae = (X - X_hat).abs().mean().item()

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

        # Training-mean baseline
        baseline_mse = X.square().mean().item()
        baseline_mae = X.abs().mean().item()

        improvement = 100 * (
            1 - mse / baseline_mse
        )

        # Print evaluation metrics
        print(f"\n{name} PCA Results")
        print("-" * 40)
        print(f"Reconstruction MSE:      {mse:.4f}")
        print(f"Reconstruction MAE:      {mae:.4f}")
        print(f"Global Pearson r:        {global_r:.4f}")
        print(f"Mean per-neuron r:       {mean_r:.4f}")
        print(f"Baseline MSE:            {baseline_mse:.4f}")
        print(f"Baseline MAE:            {baseline_mae:.4f}")
        print(f"MSE reduction:           {improvement:.2f}%")
        print(f"Valid neuron correlations: "
              f"{torch.isfinite(neuron_r).sum().item()}"
              f"/{X.shape[1]}")

#%% Explained variance

print("\nPCA Explained Variance")
print("-" * 40)

variance = pca.explained_variance_ratio_

print(f"PC1: {variance[0] * 100:.2f}%")
print(f"PC2: {variance[1] * 100:.2f}%")
print(f"Total: {variance.sum() * 100:.2f}%")

#%% Export full-session embedding to MATLAB

Z_all = pca.transform(X_all.numpy())

output_path = Path(__file__).with_name(
    f"R894-2025-09-08_{region}_PCA.mat"
)

savemat(output_path, {
    "Z_all": Z_all,
    "explained_variance_ratio": variance
})

print(f"\nSaved embedding {Z_all.shape} to {output_path}")

#%% Plot PCA embedding

plt.figure(figsize=(8, 6))

plt.scatter(
    Z_all[:, 0],
    Z_all[:, 1],
    s=2,
    alpha=0.4
)

plt.xlabel(f"PC1 ({variance[0] * 100:.2f}%)")
plt.ylabel(f"PC2 ({variance[1] * 100:.2f}%)")
plt.title(f"{region} PCA Embedding")
plt.tight_layout()
plt.show()
