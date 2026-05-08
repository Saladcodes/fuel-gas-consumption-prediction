# import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# 🌙 Dark theme settings
plt.style.use("dark_background")

sns.set_theme(style="dark")

plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#0e1117",
    "axes.edgecolor": "white",
    "axes.labelcolor": "white",
    "xtick.color": "white",
    "ytick.color": "white",
    "text.color": "white",
    "grid.color": "#444",
    "font.size": 12
})


def correlation_heatmap(df, title="Correlation Matrix"):
    import matplotlib.pyplot as plt
    import seaborn as sns
    import os

    os.makedirs("reports/figures", exist_ok=True)

    corr = df.corr()

    plt.figure(figsize=(18, 16))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        linewidths=0.2,
        linecolor="#222",
        cbar_kws={"shrink": 0.8}
    )

    plt.title(title, fontsize=18, fontweight="bold", color="white")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png", dpi=300)
    plt.close()

def plot_actual_vs_predicted(y_true, y_pred, filename, title="Actual vs Predicted"):
    import matplotlib.pyplot as plt
    import os

    os.makedirs("reports/figures", exist_ok=True)

    plt.figure(figsize=(10, 8))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.7,
        color="#00adb5",   # 🔵 neon teal (looks great on dark)
        edgecolors="white",
        s=70
    )

    plt.plot(
        [min(y_true), max(y_true)],
        [min(y_true), max(y_true)],
        color="#ff2e63",   # 🔴 neon red
        linestyle="--",
        linewidth=2
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(title, fontsize=16, fontweight="bold")

    plt.grid(True, linestyle="--", alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"reports/figures/{filename}", dpi=300)
    plt.close()

def plot_residuals(y_true, y_pred, filename, title="Residual Plot"):
    import matplotlib.pyplot as plt
    import os

    residuals = y_true - y_pred

    os.makedirs("reports/figures", exist_ok=True)

    plt.figure(figsize=(10, 8))

    plt.scatter(
        y_true,
        residuals,
        alpha=0.7,
        color="#ffd166",   # 🟡 bright yellow
        edgecolors="black",
        s=60
    )

    plt.axhline(
        y=0,
        color="#ff2e63",
        linestyle="--",
        linewidth=2
    )

    plt.xlabel("Actual Values")
    plt.ylabel("Residuals")
    plt.title(title, fontsize=16, fontweight="bold")

    plt.grid(True, linestyle="--", alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"reports/figures/{filename}", dpi=300)
    plt.close()