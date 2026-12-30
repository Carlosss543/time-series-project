import torch
from sklearn.metrics import roc_auc_score


def train_one_epoch(train_loader, model, criterion, x_mean, optimizer):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, m, delta, labels in train_loader:

        labels = labels.float().view(-1)
        output = model(x, m, delta, x_mean).view(-1)

        loss = criterion(output, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        predictions = (torch.sigmoid(output) >= 0.5).float()

        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy


def evaluate(val_loader, model, criterion, x_mean):
    model.eval()

    total_loss = 0.0
    total_samples = 0
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for x, m, delta, labels in val_loader:
            labels = labels.float()

            output = model(x, m, delta, x_mean).squeeze(-1)
            loss = criterion(output, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probs = torch.sigmoid(output)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    auc = roc_auc_score(all_labels, all_probs)

    return avg_loss, auc