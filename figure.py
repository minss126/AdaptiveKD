from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PARTITIONS = (
    ("iid", "IID", "#222222", "-", "o"),
    ("beta_0.3", r"$\beta=0.3$", "#377EB8", "-", "s"),
    ("beta_0.1", r"$\beta=0.1$", "#E41A1C", "-", "D"),
)

@dataclass(frozen=True)
class DatasetSpec:
    key: str
    label: str
    rounds: int
    smooth: int

PAPER_DATASETS = (
    DatasetSpec("cifar10", "CIFAR-10", 500, 21),
    DatasetSpec("cifar100", "CIFAR-100", 500, 21),
    DatasetSpec("tinyimagenet", "TinyImageNet", 100, 7),
    DatasetSpec("imagenet100_64", "ImageNet100-64", 100, 7),
)

PAPER_PARTITIONS = tuple(
    spec for spec in PARTITIONS if spec[0] in {"iid", "beta_0.3", "beta_0.1"}
)

def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    left = window // 2
    right = window - 1 - left
    padded = np.pad(values, (left, right), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")

def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
        }
    )

def plot_effective_lambda_per_dataset(
    roundwise_data: dict[str, dict[str, np.ndarray]],
    clientwise_data: dict[str, dict[str, np.ndarray]],
    branchwise_data: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    *,
    smooth_windows: dict[str, int] | None = None,
) -> list[Path]:

    smooth_windows = smooth_windows or {}
    partition_keys = [partition for partition, _, _, _, _ in PAPER_PARTITIONS]

    style()
    plt.rcParams.update(
        {

            "axes.labelsize": 15,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "legend.fontsize": 14,
        }
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_stems: list[Path] = []

    for dataset_index, dataset in enumerate(PAPER_DATASETS):
        fig, (top_ax, client_ax, branch_ax) = plt.subplots(
                3,
                1,
                figsize=(2.8, 5.0),
                sharey=True,
                gridspec_kw={"height_ratios": [1.05, 1.0, 1.0]},
            )

        left_margin = 0.27 if dataset_index == 0 else 0.19

        fig.subplots_adjust(
            left=left_margin,
            right=0.97,
            bottom=0.095,
            top=0.98,
            hspace=0.46,
        )

        round_maximum = 0.0

        for partition, label, color, linestyle, marker in PAPER_PARTITIONS:
            values = np.asarray(
                roundwise_data[dataset.key][partition],
                dtype=float,
            ).reshape(-1)

            if not values.size or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Invalid round-wise input: {dataset.key}/{partition}"
                )

            rounds = np.arange(1, values.size + 1)
            smooth_window = int(
                smooth_windows.get(dataset.key, dataset.smooth)
            )
            smoothed = moving_average(
                values,
                smooth_window,
            )

            round_maximum = max(
                round_maximum,
                float(np.max(values)),
            )

            top_ax.plot(
                rounds,
                smoothed,
                color=color,
                linestyle=linestyle,
                linewidth=2.0,
                marker=marker,
                markersize=6.6,
                markevery=max(1, len(rounds) // 7),
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=label,
                zorder=3,
            )

        max_round = len(roundwise_data[dataset.key][partition_keys[0]])

        top_ax.set_xlim(1, max_round * 1.08)

        if max_round == 500:
            top_ax.set_xticks([100, 300, 500])
        elif max_round == 100:
            top_ax.set_xticks([20, 60, 100])

        if dataset_index == 0:
            top_ax.set_ylabel(
                r"Round-wise $\lambda$",
                fontsize=12.5,
            )
        else:
            top_ax.set_ylabel("")

        top_ax.tick_params(axis="both")
        top_ax.grid(
            axis="y",
            color="#D7DCE2",
            linewidth=0.7,
            alpha=0.8,
        )

        distributions = [
            np.asarray(
                clientwise_data[dataset.key][partition],
                dtype=float,
            ).reshape(-1)
            for partition in partition_keys
        ]

        if any(
            not values.size or not np.all(np.isfinite(values))
            for values in distributions
        ):
            raise ValueError(
                f"Invalid client-wise input for {dataset.key}"
            )

        client_maximum = max(
            float(np.max(values))
            for values in distributions
        )
        branch_values = [
            np.asarray(branchwise_data[dataset.key][partition], dtype=float)
            for partition in partition_keys
        ]
        if any(values.shape != (3,) or not np.all(np.isfinite(values)) for values in branch_values):
            raise ValueError(f"Invalid branch-wise input for {dataset.key}")
        branch_maximum = max(float(np.max(values)) for values in branch_values)

        dataset_upper = max(
            0.05,
            float(
                np.ceil(
                    max(round_maximum, client_maximum, branch_maximum)
                    * 1.16
                    / 0.05
                )
                * 0.05
            ),
        )

        top_ax.set_ylim(0.0, dataset_upper)

        positions = np.arange(
            1,
            len(PAPER_PARTITIONS) + 1,
        )

        boxes = client_ax.boxplot(
            distributions,
            positions=positions,
            widths=0.48,
            vert=True,
            patch_artist=True,
            showfliers=False,
            medianprops={
                "color": "white",
                "linewidth": 1.5,
            },
            whiskerprops={
                "color": "#59677A",
                "linewidth": 1.0,
            },
            capprops={
                "color": "#59677A",
                "linewidth": 1.0,
            },
        )

        for patch, (_, _, color, _, _) in zip(
            boxes["boxes"],
            PAPER_PARTITIONS,
        ):
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.1)
            patch.set_alpha(0.75)

        for row, (
            position,
            values,
            (_, _, color, _, _),
        ) in enumerate(
            zip(
                positions,
                distributions,
                PAPER_PARTITIONS,
            )
        ):
            rng = np.random.default_rng(
                104729 + 101 * dataset_index + row
            )
            jitter = rng.uniform(
                -0.15,
                0.15,
                size=values.size,
            )

            client_ax.scatter(
                position + jitter,
                values,
                s=10,
                color=color,
                alpha=0.32,
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
            mean = float(np.mean(values))

            client_ax.scatter(
                position,
                mean,
                marker="X",
                s=64,
                color="#111827",
                edgecolor="white",
                linewidth=1.0,
                zorder=4,
            )

            client_ax.annotate(
                f"{mean:.3f}",
                xy=(position, mean),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=13,
                color="#111827",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 0.3,
                },
                zorder=5,
            )

        client_ax.set_xlim(
            0.55,
            len(PAPER_PARTITIONS) + 0.45,
        )
        client_ax.set_xticks(
            positions,
            ["IID", r"$\beta=0.3$", r"$\beta=0.1$"],
        )
        if dataset_index == 0:
            client_ax.set_ylabel(
                r"Client-wise $\lambda$",
                fontsize=12.5,
            )
        else:
            client_ax.set_ylabel("")

        client_ax.tick_params(axis="both")
        client_ax.grid(
            axis="y",
            color="#D7DCE2",
            linewidth=0.7,
            alpha=0.8,
        )

        branch_positions = np.arange(1, 4)
        for offset, values, (_, label, color, _, _) in zip(
            (-0.23, 0.0, 0.23), branch_values, PAPER_PARTITIONS
        ):
            branch_ax.bar(
                branch_positions + offset, values, width=0.21,
                color=color, edgecolor="white", linewidth=0.5, label=label, zorder=3,
            )
        branch_ax.set_xlim(0.55, 3.45)
        branch_ax.set_xticks(branch_positions, ("B1", "B2", "B3"))
        if dataset_index == 0:
            branch_ax.set_ylabel(r"Branch-wise $\lambda$", fontsize=12.5)
        branch_ax.grid(axis="y", color="#D7DCE2", linewidth=0.7, alpha=0.8)

        for ax in (top_ax, client_ax, branch_ax):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_linewidth(0.9)
            ax.spines["bottom"].set_linewidth(0.9)

        stem = output_dir / f"effective_lambda_{dataset.key}"

        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)

        output_stems.append(stem)

    fig, ax = plt.subplots(figsize=(3.8, 0.78))
    handles = []

    for _, label, color, linestyle, marker in PAPER_PARTITIONS:
        handle, = ax.plot(
            [],
            [],
            color=color,
            linestyle=linestyle,
            linewidth=2.4,
            marker=marker,
            markersize=11.0,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=1.4,
            label=label,
        )
        handles.append(handle)

    ax.axis("off")

    legend = fig.legend(
        handles=handles,
        loc="center",
        ncol=len(PAPER_PARTITIONS),
        frameon=True,
        framealpha=1.0,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.9,
        borderpad=0.32,
        fontsize=20,
    )
    legend.get_frame().set_edgecolor("#4B5563")
    legend.get_frame().set_linewidth(0.9)

    fig.savefig(
        output_dir / "main_partition_legend.pdf",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)

    return output_stems

APPENDIX_CONFIG_KEYS = (
    "epochs",
    "sample_fraction",
    "round",
    "lr",
    "momentum",
    "reg",
    "batch_size",
    "test_batch_size",
    "min_require_size",
    "paired_resnet_init",
    "preserve_byot_proxy_rng",
    "mu",
    "calibration_temp",
    "byot_round_lambda_warmup",
)

APPENDIX_EXCLUDED_PATH_TOKENS = (
    "ablation",
    "sanity",
    "long_horizon",
    "r300",
)

APPENDIX_PARTITIONS = frozenset(("iid", "beta_0.1"))

CANONICAL_ROUNDS = {
    "cifar10": 500,
    "cifar100": 500,
    "tinyimagenet": 100,
    "imagenet100_64": 100,
}
