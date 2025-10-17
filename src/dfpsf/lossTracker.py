from datetime import datetime


class LossTracker:
    def __init__(self, loss_path):
        self.history = {
            "total_loss": [],
            "image_match_loss": [],
            "size_penalty_loss": [],
            "regularization_loss": [],
            "smoothness_penalty_loss": [],
            "iteration": [],
        }
        self.current_iter = 0
        self.loss_path = loss_path
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def update(
        self,
        image_match_loss,
        size_penalty_loss,
        regularization,
        smoothness_penalty_loss,
        total_loss,
    ):
        """Update loss history with current values"""
        self.history["iteration"].append(self.current_iter)
        self.history["total_loss"].append(total_loss.item())
        self.history["image_match_loss"].append(image_match_loss.item())
        self.history["size_penalty_loss"].append(size_penalty_loss.item())
        self.history["regularization_loss"].append(regularization.item())
        self.history["smoothness_penalty_loss"].append(smoothness_penalty_loss.item())
        self.current_iter += 1

    def save_to_csv(self, filename="loss_history.csv"):
        """Save loss history to CSV file"""
        import pandas as pd

        df = pd.DataFrame(self.history)
        df.to_csv(filename, index=False)
        return filename

    def plot_losses(self, save_path=None):
        """Plot all losses on the same figure with different scales"""
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[2, 1])

        # Plot total loss on its own scale
        ax1.plot(
            self.history["iteration"],
            self.history["total_loss"],
            label="Total Loss",
            color="black",
            linewidth=2,
        )
        ax1.set_ylabel("Total Loss", color="black")
        ax1.tick_params(axis="y", labelcolor="black")
        ax1.set_title("Loss Evolution During Optimization")
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale("log")

        # Plot component losses on a separate subplot
        ax2.plot(
            self.history["iteration"],
            self.history["image_match_loss"],
            label="Image Match Loss",
            color="blue",
        )
        ax2.plot(
            self.history["iteration"],
            self.history["size_penalty_loss"],
            label="Size Penalty Loss",
            color="red",
        )
        ax2.plot(
            self.history["iteration"],
            self.history["smoothness_penalty_loss"],
            label="Smoothness Penalty Loss",
            color="green",
        )
        ax2.plot(
            self.history["iteration"],
            self.history["regularization_loss"],
            label=r"$L^2$ Penalty Loss",
            color="orange",
        )
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Component Losses")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale("log")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
