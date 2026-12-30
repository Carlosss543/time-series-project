import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from models import GRUD
from argparse import Namespace
from engine import train_one_epoch, evaluate
import torch.nn as nn

device = "cpu"

args = Namespace(
    batch_size = 128,
    num_epochs = 10,
    lr = 1e-3
)

data = torch.load("physionet_2012/physionet_filtered.pt")
X, M, Delta, mortality_labels = data["X"], data["M"], data["Delta"], data["mortality_task"]

N, T, D = X.shape

print(X.shape, M.shape, Delta.shape, mortality_labels.shape)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

folds = []

for train_idx, val_idx in skf.split(torch.zeros(N), mortality_labels.numpy()):

    # get the time series and masks of the current fold
    train_idx = torch.tensor(train_idx)
    val_idx = torch.tensor(val_idx)

    x_train = X[train_idx]
    m_train = M[train_idx]

    # normalize with the mean and std computed on the fold
    mean = torch.zeros(D)
    std = torch.zeros(D)

    for d in range(D):
        observed = x_train[:, :, d][m_train[:, :, d].bool()]
        mean[d] = observed.mean()
        std[d] = torch.clamp(observed.std(), min=1e-8)

    X_norm = (X - mean) / std

    # empirical mean per variable, useful for GRU-D
    means = torch.stack([X_norm[train_idx, :, d][m_train[:, :, d].bool()].mean() for d in range(D)])

    # create the loaders
    train_set = TensorDataset(X_norm[train_idx], M[train_idx], Delta[train_idx], mortality_labels[train_idx])
    val_set = TensorDataset(X_norm[val_idx], M[val_idx], Delta[val_idx], mortality_labels[val_idx])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    folds.append({
        "train_loader": train_loader,
        "val_loader": val_loader,
        "mean": mean,
        "std": std,
        "empirical_means": means
    })

fold_results = []

for fold_idx, fold in enumerate(folds):

    print(f"\n========== FOLD {fold_idx + 1}/5 ==========")

    train_loader = fold["train_loader"]
    val_loader = fold["val_loader"]
    empirical_means = fold["empirical_means"]

    model = GRUD(input_dim=33, h_dim=20, output_dim=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_auc": []
    }

    for epoch in range(args.num_epochs):

        train_loss, train_accuracy = train_one_epoch(train_loader, model, criterion, empirical_means, optimizer)

        val_loss, val_auc = evaluate(val_loader, model, criterion, empirical_means)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_accuracy)
        history["val_auc"].append(val_auc)

        print(
            f"Epoch [{epoch + 1:02d}/{args.num_epochs}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Train Acc: {train_accuracy:.4f} "
            f"| Val AUC: {val_auc:.4f}"
        )

    fold_results.append(history)