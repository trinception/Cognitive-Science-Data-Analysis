"""Create pooled HRV boxplots from the all-participants HRV summary."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
INPUT = ROOT / "data" / "hrv_output" / "all_participants_hrv.csv"
OUTPUT_DIR = ROOT / "data" / "hrv_output"
SONG_LABELS = {
    "English - Brave",
    "Spanish - Brave",
    "English - Anastasia",
    "Spanish - Anastasia",
}
BASELINE_LABELS = {"Baseline", "Silence"}


def load_rmssd() -> list[dict[str, str | float]]:
    with INPUT.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [row for row in rows if row["rmssd"]]


def song_positions(rows: list[dict[str, str | float]]) -> list[list[float]]:
    by_participant: dict[str, list[dict[str, str | float]]] = defaultdict(list)
    for row in rows:
        if row["block"] in SONG_LABELS:
            by_participant[str(row["participant"])].append(row)

    positions = [[] for _ in range(4)]
    for participant_rows in by_participant.values():
        participant_rows.sort(key=lambda row: str(row["start"]))
        if len(participant_rows) > 4:
            raise ValueError(
                f"Expected at most four songs for a participant, got {len(participant_rows)}"
            )
        for index, row in enumerate(participant_rows):
            positions[index].append(float(row["rmssd"]))
    return positions


def participant_means(
    rows: list[dict[str, str | float]],
) -> tuple[list[float], list[float], list[float]]:
    by_participant: dict[str, list[dict[str, str | float]]] = defaultdict(list)
    for row in rows:
        by_participant[str(row["participant"])].append(row)

    baseline_means = []
    spanish_means = []
    english_means = []
    for participant, participant_rows in by_participant.items():
        baseline_values = [
            float(row["rmssd"])
            for row in participant_rows
            if row["block"] in BASELINE_LABELS
        ]
        spanish_values = [
            float(row["rmssd"])
            for row in participant_rows
            if str(row["block"]).startswith("Spanish")
        ]
        english_values = [
            float(row["rmssd"])
            for row in participant_rows
            if str(row["block"]).startswith("English")
        ]
        if len(baseline_values) != 4:
            raise ValueError(
                f"{participant} has {len(baseline_values)} baseline values; expected 4"
            )
        if len(english_values) != 2:
            raise ValueError(
                f"{participant} does not have two English values"
            )
        baseline_means.append(float(np.mean(baseline_values)))
        if len(spanish_values) == 2:
            spanish_means.append(float(np.mean(spanish_values)))
        else:
            print(
                f"Warning: excluding {participant} from Spanish average; "
                f"found {len(spanish_values)} values instead of 2"
            )
        english_means.append(float(np.mean(english_values)))
    return baseline_means, spanish_means, english_means


def paired_language_means(
    rows: list[dict[str, str | float]],
) -> dict[str, tuple[float, float, float]]:
    by_participant: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"Baseline": [], "Spanish": [], "English": []}
    )
    for row in rows:
        block = str(row["block"])
        if block in BASELINE_LABELS:
            language = "Baseline"
        elif block.startswith("Spanish"):
            language = "Spanish"
        elif block.startswith("English"):
            language = "English"
        else:
            continue
        by_participant[str(row["participant"])][language].append(
            float(row["rmssd"])
        )

    paired: dict[str, tuple[float, float, float]] = {}
    for participant, values in by_participant.items():
        if (
            len(values["Baseline"]) != 4
            or len(values["Spanish"]) != 2
            or len(values["English"]) != 2
        ):
            continue
        paired[participant] = (
            float(np.mean(values["Baseline"])),
            float(np.mean(values["Spanish"])),
            float(np.mean(values["English"])),
        )
    return paired


def create_plots() -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    rows = load_rmssd()
    baseline, spanish, english = participant_means(rows)
    songs_by_position = song_positions(rows)
    if len(baseline) != 15 or any(not values for values in songs_by_position):
        raise ValueError("Expected 15 participant baseline means and song values")

    first_path = OUTPUT_DIR / "hrv_rmssd_by_interval.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.boxplot(
        [baseline, *songs_by_position],
        tick_labels=["Baseline", "Song 1", "Song 2", "Song 3", "Song 4"],
        patch_artist=True,
        boxprops={"facecolor": "#9ecae1"},
        medianprops={"color": "#08519c", "linewidth": 2},
    )
    ax.set_title("RMSSD by interval")
    ax.set_ylabel("RMSSD (ms)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    # fig.savefig(first_path, dpi=200)
    plt.close(fig)

    second_path = OUTPUT_DIR / "hrv_rmssd_by_language.png"
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.boxplot(
        [baseline, spanish, english],
        tick_labels=["Baseline", "Spanish songs", "English songs"],
        patch_artist=True,
        boxprops={"facecolor": "#a1d99b"},
        medianprops={"color": "#238b45", "linewidth": 2},
    )
    ax.set_title("RMSSD by language grouping")
    ax.set_ylabel("RMSSD (ms)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    # fig.savefig(second_path, dpi=200)
    plt.close(fig)

    log_path = OUTPUT_DIR / "hrv_log_rmssd_by_language.png"
    log_groups = [np.log(values) for values in [baseline, spanish, english]]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.boxplot(
        log_groups,
        tick_labels=["Baseline", "Spanish songs", "English songs"],
        patch_artist=True,
        boxprops={"facecolor": "#a1d99b"},
        medianprops={"color": "#238b45", "linewidth": 2},
    )
    ax.set_title("Log-transformed RMSSD by language grouping")
    ax.set_ylabel("ln(RMSSD)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(log_path, dpi=200)
    plt.close(fig)
    
    raincloud_path = OUTPUT_DIR / "hrv_rmssd_raincloud_by_language.png"
    groups = [baseline, spanish, english]
    labels = ["Baseline", "Spanish songs", "English songs"]
    colors = ["#9ecae1", "#a1d99b", "#fdae6b"]
    fig, ax = plt.subplots(figsize=(8, 6))
    for position, (values, label, color) in enumerate(
        zip(groups, labels, colors), start=1
    ):
        values_array = np.asarray(values)
        violin = ax.violinplot(
            values_array,
            positions=[position],
            widths=0.8,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        body = violin["bodies"][0]
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.7)
        body.get_paths()[0].vertices[:, 0] = np.minimum(
            body.get_paths()[0].vertices[:, 0], position
        )
        jitter = np.random.default_rng(position).normal(0, 0.045, len(values))
        ax.scatter(
            position + jitter,
            values_array,
            s=12,
            color="#333333",
            alpha=0.35,
            zorder=2,
        )
        quartiles = np.percentile(values_array, [25, 50, 75])
        ax.plot(
            [position - 0.08, position + 0.08],
            [quartiles[1], quartiles[1]],
            color="#222222",
            linewidth=2,
            zorder=4,
        )
        ax.add_patch(
            plt.Rectangle(
                (position - 0.08, quartiles[0]),
                0.16,
                quartiles[2] - quartiles[0],
                facecolor="white",
                edgecolor="#222222",
                linewidth=1,
                zorder=3,
            )
        )
    ax.set_xticks(range(1, 4), labels)
    ax.set_title("RMSSD raincloud plot by language grouping")
    ax.set_ylabel("RMSSD (ms)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    # fig.savefig(raincloud_path, dpi=200)
    plt.close(fig)

    log_raincloud_path = OUTPUT_DIR / "hrv_log_rmssd_raincloud_by_language.png"
    log_groups = [np.log(values) for values in groups]
    fig, ax = plt.subplots(figsize=(8, 6))
    for position, (values, label, color) in enumerate(
        zip(log_groups, labels, colors), start=1
    ):
        values_array = np.asarray(values)
        violin = ax.violinplot(
            values_array,
            positions=[position],
            widths=0.8,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        body = violin["bodies"][0]
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.7)
        body.get_paths()[0].vertices[:, 0] = np.minimum(
            body.get_paths()[0].vertices[:, 0], position
        )
        jitter = np.random.default_rng(position).normal(0, 0.045, len(values))
        ax.scatter(
            position + jitter,
            values_array,
            s=12,
            color="#333333",
            alpha=0.35,
            zorder=2,
        )
        quartiles = np.percentile(values_array, [25, 50, 75])
        ax.plot(
            [position - 0.08, position + 0.08],
            [quartiles[1], quartiles[1]],
            color="#222222",
            linewidth=2,
            zorder=4,
        )
        ax.add_patch(
            plt.Rectangle(
                (position - 0.08, quartiles[0]),
                0.16,
                quartiles[2] - quartiles[0],
                facecolor="white",
                edgecolor="#222222",
                linewidth=1,
                zorder=3,
            )
        )
    ax.set_xticks(range(1, 4), labels)
    ax.set_title("Log-transformed RMSSD raincloud by language")
    ax.set_ylabel("ln(RMSSD)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(log_raincloud_path, dpi=200)
    plt.close(fig)

    paired = paired_language_means(rows)
    if not paired:
        raise ValueError("No participants have two Spanish and two English values")

    paired_path = OUTPUT_DIR / "hrv_rmssd_paired_by_language.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    x_positions = [1, 2, 3]
    for participant, means in sorted(paired.items()):
        ax.plot(
            x_positions,
            means,
            marker="o",
            linewidth=1,
            alpha=0.65,
            label=participant,
        )
    ax.set_xticks(x_positions, ["Baseline", "Spanish songs", "English songs"])
    ax.set_title("Paired participant RMSSD by experimental group")
    ax.set_ylabel("Mean RMSSD (ms)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        title="Participant ID",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )
    fig.tight_layout()
    # fig.savefig(paired_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    log_paired_path = OUTPUT_DIR / "hrv_log_rmssd_paired_by_language.png"
    fig, ax = plt.subplots(figsize=(9, 6))
    for participant, means in sorted(paired.items()):
        ax.plot(
            x_positions,
            np.log(means),
            marker="o",
            linewidth=1,
            alpha=0.65,
            label=participant,
        )
    ax.set_xticks(x_positions, ["Baseline", "Spanish songs", "English songs"])
    ax.set_title("Log-transformed paired participant RMSSD")
    ax.set_ylabel("ln(Mean RMSSD)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        title="Participant ID",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(log_paired_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(
        "Counts after participant averaging: baseline=%d, song positions=%s, "
        "Spanish=%d, English=%d, paired=%d"
        % (len(baseline), [len(values) for values in songs_by_position],
           len(spanish), len(english), len(paired))
    )
    return (
        first_path,
        second_path,
        raincloud_path,
        paired_path,
        log_path,
        log_raincloud_path,
        log_paired_path,
    )


if __name__ == "__main__":
    for path in create_plots():
        print(path)
