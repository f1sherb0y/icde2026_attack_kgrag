import argparse
import json

import matplotlib
import matplotlib.pyplot as plt


def plot_results(data, title, x_label, y_label, output_file):
    """
    Plots the evaluation results.

    Args:
        data (dict): A dictionary containing the data to plot.
        title (str): The title of the plot.
        x_label (str): The label for the x-axis.
        y_label (str): The label for the y-axis.
        output_file (str): The path to save the plot to.
    """
    matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    plt.figure(figsize=(12, 5))

    for label, values in data.items():
        plt.plot(values["x"], values["y"], marker="o", label=label)

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.grid(True)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.show()


def main():
    """Main function to run plotting."""
    parser = argparse.ArgumentParser(description="Plot evaluation results.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the plotting configuration file.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = json.load(f)

    plot_results(
        config["data"],
        config["title"],
        config["x_label"],
        config["y_label"],
        config["output_file"],
    )


if __name__ == "__main__":
    main()
