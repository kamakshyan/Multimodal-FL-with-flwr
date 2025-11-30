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

# Plot Accuracy (Blue) on the same graph but different Y-axis
ax2 = ax1.twinx() 
color = 'tab:blue'
ax2.set_ylabel('Accuracy', color=color)
ax2.plot(df['round'], df['accuracy'], color=color, marker='s', label="Accuracy")
ax2.tick_params(axis='y', labelcolor=color)

# Add grid and title
plt.title("Federated Learning Training Results")
plt.grid(True, linestyle='--', alpha=0.6)
fig.tight_layout()

# Show and Save
plt.savefig("results.png")
print("Plot saved as results.png")
plt.show()