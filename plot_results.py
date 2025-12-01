import pandas as pd
import matplotlib.pyplot as plt

# 1. Read the CSV
df = pd.read_csv("metrics.csv")

# 2. Setup the plot
fig, ax1 = plt.subplots(figsize=(8, 5))

# Plot Loss (Red)
color = 'tab:red'
ax1.set_xlabel('Round')
ax1.set_ylabel('Loss', color=color)
ax1.plot(df['round'], df['loss'], color=color, marker='o', label="Loss")
ax1.tick_params(axis='y', labelcolor=color)

# Plot Accuracy (Blue/Green) on the same graph but different Y-axis
ax2 = ax1.twinx() 
ax2.set_ylabel('Accuracy')
ax2.plot(df['round'], df['global_accuracy'], color='tab:blue', marker='s', label="Global Accuracy")
ax2.plot(df['round'], df['personalized_accuracy'], color='tab:green', marker='^', label="Personalized Accuracy")
ax2.tick_params(axis='y')

# Combine legends
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right")

# Add grid and title
plt.title("Federated Learning Training Results")
plt.grid(True, linestyle='--', alpha=0.6)
fig.tight_layout()

# Show and Save
plt.savefig("results.png")
print("Plot saved as results.png")
plt.show()