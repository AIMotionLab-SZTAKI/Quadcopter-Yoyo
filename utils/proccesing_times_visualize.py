import matplotlib.pyplot as plt   # Plotting library
import numpy as np                # Numerical computations

# Processing time data measured per period (in milliseconds)
t_proc = np.array([
    37.18, 18.31, 20.94, 20.66, 21.54, 19.69, 18.50, 19.40, 22.18, 18.97,
    20.90, 18.06, 18.05, 18.21, 18.31, 19.67, 24.90, 39.86, 35.52, 29.15,
    21.88, 18.17, 18.15, 18.23, 18.08, 23.84, 18.09, 19.05, 18.58, 18.13,
    18.08, 18.15, 18.17, 18.05, 18.07, 23.51, 18.06, 22.41, 18.41, 19.40
])

# Period index (1-based)
periods = np.arange(1, len(t_proc) + 1)

# Average processing time
avg_val = np.mean(t_proc)

# Worst-case (maximum) processing time
worst_val = np.max(t_proc)

# Create figure and axis
fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)

# Plot processing times over periods
ax.plot(periods, t_proc, marker="o", linewidth=1.5, label="Processing times")

# Plot average processing time as a horizontal dashed line
ax.axhline(
    avg_val,
    linestyle="--",
    color="darkred",
    linewidth=1.5,
    label=f"Average = {avg_val:.2f} ms"
)

# Plot worst-case processing time as a horizontal dashed line
ax.axhline(
    worst_val,
    linestyle="--",
    color="red",
    linewidth=1.5,
    label=f"Worst-case = {worst_val:.2f} ms"
)

# Axis labels
ax.set_xlabel("Period")
ax.set_ylabel("Processing time $t_{\\text{proc}}$ [ms]")

# Plot title
ax.set_title("Solver Processing Time per Period")

# Legend configuration
ax.legend(loc="upper right", fontsize=9, framealpha=0.7)

# Save figure as SVG
plt.savefig("processing_times_over_periods.svg", format="svg")

# Display plot
plt.show()
