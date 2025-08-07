import random
import numpy as np

import torch
import torch.nn.functional as F
from torch import optim
from matplotlib import pyplot as plt

from Neural_network import ESIM
from prework import get_batch

# 选择设备：优先 GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Using device:", device)

def NN_embedding(model, train_loader, test_loader, learning_rate, epochs):
    """训练与评估函数"""
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = F.cross_entropy

    train_loss, test_loss = [], []
    train_acc, test_acc = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        for x1_batch, x2_batch, y_batch in train_loader:
            # 转为 Tensor 并搬到 device
            if not isinstance(x1_batch, torch.Tensor):
                x1_batch = torch.tensor(x1_batch, dtype=torch.long, device=device)
            else:
                x1_batch = x1_batch.to(device)
            if not isinstance(x2_batch, torch.Tensor):
                x2_batch = torch.tensor(x2_batch, dtype=torch.long, device=device)
            else:
                x2_batch = x2_batch.to(device)
            if not isinstance(y_batch, torch.Tensor):
                y_batch = torch.tensor(y_batch, dtype=torch.long, device=device)
            else:
                y_batch = y_batch.to(device)

            optimizer.zero_grad()
            preds = model(x1_batch, x2_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()

        # 评估
        model.eval()
        running_tr_loss, running_te_loss = 0.0, 0.0
        batch_tr_acc, batch_te_acc = [], []

        with torch.no_grad():
            # 训练集
            for x1_batch, x2_batch, y_batch in train_loader:
                if not isinstance(x1_batch, torch.Tensor):
                    x1_batch = torch.tensor(x1_batch, dtype=torch.long, device=device)
                else:
                    x1_batch = x1_batch.to(device)
                if not isinstance(x2_batch, torch.Tensor):
                    x2_batch = torch.tensor(x2_batch, dtype=torch.long, device=device)
                else:
                    x2_batch = x2_batch.to(device)
                if not isinstance(y_batch, torch.Tensor):
                    y_batch = torch.tensor(y_batch, dtype=torch.long, device=device)
                else:
                    y_batch = y_batch.to(device)

                preds = model(x1_batch, x2_batch)
                loss = loss_fn(preds, y_batch)
                running_tr_loss += loss.item()

                y_pred = preds.argmax(dim=1)
                acc = (y_pred == y_batch).float().mean().item()
                batch_tr_acc.append(acc)

            # 测试集
            for x1_batch, x2_batch, y_batch in test_loader:
                if not isinstance(x1_batch, torch.Tensor):
                    x1_batch = torch.tensor(x1_batch, dtype=torch.long, device=device)
                else:
                    x1_batch = x1_batch.to(device)
                if not isinstance(x2_batch, torch.Tensor):
                    x2_batch = torch.tensor(x2_batch, dtype=torch.long, device=device)
                else:
                    x2_batch = x2_batch.to(device)
                if not isinstance(y_batch, torch.Tensor):
                    y_batch = torch.tensor(y_batch, dtype=torch.long, device=device)
                else:
                    y_batch = y_batch.to(device)

                preds = model(x1_batch, x2_batch)
                loss = loss_fn(preds, y_batch)
                running_te_loss += loss.item()

                y_pred = preds.argmax(dim=1)
                acc = (y_pred == y_batch).float().mean().item()
                batch_te_acc.append(acc)

        avg_tr_loss = running_tr_loss / len(batch_tr_acc)
        avg_te_loss = running_te_loss / len(batch_te_acc)
        avg_tr_acc = sum(batch_tr_acc) / len(batch_tr_acc)
        avg_te_acc = sum(batch_te_acc) / len(batch_te_acc)

        train_loss.append(avg_tr_loss)
        test_loss.append(avg_te_loss)
        train_acc.append(avg_tr_acc)
        test_acc.append(avg_te_acc)

        print(f"Epoch {epoch}/{epochs}")
        print(f" Train loss: {avg_tr_loss:.4f}, acc: {avg_tr_acc:.4f}")
        print(f" Test  loss: {avg_te_loss:.4f}, acc: {avg_te_acc:.4f}\n")

    return train_loss, test_loss, train_acc, test_acc


def plot(random_embedding, glove_embedding, in_features, hidden_size, learning_rate, batch_size, epochs):
    """绘图主函数"""
    # DataLoader
    train_random = get_batch(
        random_embedding.train_matrix1,
        random_embedding.train_matrix2,
        random_embedding.train_y,
        batch_size
    )
    test_random = get_batch(
        random_embedding.test_matrix1,
        random_embedding.test_matrix2,
        random_embedding.test_y,
        batch_size
    )
    train_glove = get_batch(
        glove_embedding.train_matrix1,
        glove_embedding.train_matrix2,
        glove_embedding.train_y,
        batch_size
    )
    test_glove = get_batch(
        glove_embedding.test_matrix1,
        glove_embedding.test_matrix2,
        glove_embedding.test_y,
        batch_size
    )

    # 固定随机种子
    random.seed(2025)
    np.random.seed(2025)
    torch.manual_seed(2025)
    torch.cuda.manual_seed_all(2025)

    # 模型实例化并搬到 device
    random_model = ESIM(
        in_features,
        hidden_size,
        random_embedding.len_words,
        longest=random_embedding.longest
    ).to(device)

    glove_model = ESIM(
        in_features,
        hidden_size,
        glove_embedding.len_words,
        longest=glove_embedding.longest,
        weight=torch.tensor(glove_embedding.embedding, dtype=torch.float, device=device)
    ).to(device)

    # 训练 & 评估
    trl_ran, tsl_ran, tra_ran, tea_ran = NN_embedding(
        random_model,
        train_random,
        test_random,
        learning_rate,
        epochs
    )
    trl_glo, tsl_glo, tra_glo, tea_glo = NN_embedding(
        glove_model,
        train_glove,
        test_glove,
        learning_rate,
        epochs
    )

    iters = list(range(1, epochs + 1))

    # 绘制 Loss 和 Accuracy 曲线
    plt.figure(figsize=(8, 8))

    plt.subplot(2, 2, 1)
    plt.plot(iters, trl_ran, '--', label='RANDOM')
    plt.plot(iters, trl_glo, '--', label='GLOVE')
    plt.title("Train Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 2)
    plt.plot(iters, tsl_ran, '--', label='RANDOM')
    plt.plot(iters, tsl_glo, '--', label='GLOVE')
    plt.title("Test Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 3)
    plt.plot(iters, tra_ran, '--', label='RANDOM')
    plt.plot(iters, tra_glo, '--', label='GLOVE')
    plt.title("Train Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)

    plt.subplot(2, 2, 4)
    plt.plot(iters, tea_ran, '--', label='RANDOM')
    plt.plot(iters, tea_glo, '--', label='GLOVE')
    plt.title("Test Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('main_plot.jpg')
    plt.show()
