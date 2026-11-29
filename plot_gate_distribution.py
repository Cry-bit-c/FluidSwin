import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ablation_config import AblationConfig
from ablation_model_cry import create_ablation_model
from dataset import DatasetManager

# -----------------------------
# 路径设置
# -----------------------------

CONFIG_PATH = "/root/autodl-tmp/2stage_LNN_20260116/LNNGategraph/ablation_study/logs_grid_reverse/exp_14_20260303_063404/config.json"
MODEL_PATH = "/root/autodl-tmp/2stage_LNN_20260116/knee_kl_0302_SwinLNN_abaltion1/ablation_study/best_LNNGate_model_reverse/best_model_exp_1_acc_71.20.pth"

OUTPUT_FIG = "gate_distribution.png"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# -----------------------------
# 读取 config.json
# -----------------------------

def load_config(config_path):

    with open(config_path, "r") as f:
        config_dict = json.load(f)

    config = AblationConfig()

    from pathlib import Path

    for k, v in config_dict.items():

        if hasattr(config, k):

            if k in ["data_dir", "train_dir", "val_dir", "test_dir",
                    "timestamp_dir", "output_dir", "model_dir", "log_file"]:

                setattr(config, k, Path(v))

            else:

                setattr(config, k, v)

    return config


# -----------------------------
# 收集 gate
# -----------------------------

def collect_gates(model, test_loader):

    model.eval()

    all_gates = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            logits, gates = model(images)

            gates = gates.squeeze(-1)   # [B,4]

            all_gates.append(gates.cpu())
            all_labels.append(labels)

    all_gates = torch.cat(all_gates, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return all_gates, all_labels


# -----------------------------
# 计算 KL 各自 gate 平均
# -----------------------------

def compute_gate_statistics(gates, labels, num_classes):

    gate_means = []

    for kl in range(num_classes):

        kl_gates = gates[labels == kl]

        if len(kl_gates) == 0:
            gate_means.append(np.zeros(gates.shape[1]))
        else:
            gate_means.append(kl_gates.mean(0).numpy())

    return np.array(gate_means)


# -----------------------------
# 绘图
# -----------------------------

def plot_gate_distribution(gate_means, save_path):

    scales = ["P4(coarse)", "P3", "P2", "P1(fine)"]

    for kl in range(gate_means.shape[0]):

        plt.plot(
            scales,
            gate_means[kl],
            marker="o",
            linewidth=2,
            label=f"KL{kl}"
        )

    plt.xlabel("Feature Scale", fontsize=14)
    plt.ylabel("Gate Weight", fontsize=14)
    plt.title("Scale Gate Distribution Across KL Grades", fontsize=16)

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(save_path, dpi=300)

    print("Gate figure saved to:", save_path)

    plt.show()


# -----------------------------
# 主程序
# -----------------------------

def main():

    print("Loading config...")

    config = load_config(CONFIG_PATH)

    print("Building dataset...")

    dataset_manager = DatasetManager(config)
    dataset_manager.setup()

    test_loader = dataset_manager.test_loader

    print("Building model...")

    model = create_ablation_model(config)

    # model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))

    model = model.to(DEVICE)

    print("Collecting gates...")

    gates, labels = collect_gates(model, test_loader)

    print("Computing statistics...")

    gate_means = compute_gate_statistics(
        gates,
        labels,
        config.num_classes
    )

    print("Gate means:")
    print(gate_means)

    print("Plotting figure...")

    plot_gate_distribution(gate_means, OUTPUT_FIG)


if __name__ == "__main__":

    main()