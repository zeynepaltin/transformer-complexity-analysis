
import re
import pandas as pd

with open("power_test.txt", "r") as file:
    content = file.read()

samples = re.split(
    r"\*\*\* Sampled system activity",
    content
)[1:]

results = []

for i, sample in enumerate(samples, start=1):

    elapsed = re.search(
        r"([\d.]+)ms elapsed", sample
    )

    cpu = re.search(
        r"CPU Power:\s*([\d.]+) mW", sample
    )

    gpu = re.search(
        r"GPU Power:\s*([\d.]+) mW", sample
    )

    ane = re.search(
        r"ANE Power:\s*([\d.]+) mW", sample
    )

    combined = re.search(
        r"Combined Power.*?:\s*([\d.]+) mW",
        sample
    )

    if not all([elapsed, cpu, gpu, ane, combined]):
        continue

    duration = float(elapsed.group(1)) / 1000

    cpu_w = float(cpu.group(1)) / 1000
    gpu_w = float(gpu.group(1)) / 1000
    ane_w = float(ane.group(1)) / 1000
    combined_w = float(combined.group(1)) / 1000

    results.append({
        "sample": i,
        "duration_seconds": duration,
        "cpu_power_w": cpu_w,
        "gpu_power_w": gpu_w,
        "ane_power_w": ane_w,
        "combined_power_w": combined_w,
        "cpu_energy_j": cpu_w * duration,
        "gpu_energy_j": gpu_w * duration,
        "ane_energy_j": ane_w * duration,
        "combined_energy_j": combined_w * duration
    })

if not results:
    raise ValueError("No valid power samples found.")

df = pd.DataFrame(results)

total_duration = df["duration_seconds"].sum()
total_energy = df["combined_energy_j"].sum()

print("\n===== ENERGY RESULTS =====")

print(f"Samples: {len(df)}")
print(f"Duration: {total_duration:.4f} seconds")

print(
    f"CPU Energy: "
    f"{df['cpu_energy_j'].sum():.4f} J"
)

print(
    f"GPU Energy: "
    f"{df['gpu_energy_j'].sum():.4f} J"
)

print(
    f"ANE Energy: "
    f"{df['ane_energy_j'].sum():.4f} J"
)

print(f"Combined Energy: {total_energy:.4f} J")

print(
    f"Average Power: "
    f"{total_energy / total_duration:.4f} W"
)

print(f"Energy in Wh: {total_energy / 3600:.6f}")

df.to_csv("power_test_results.csv", index=False)

print("\nResults saved to power_test_results.csv")
