import subprocess

command = [
    "sudo",
    "-n",
    "powermetrics",
    "--samplers", "cpu_power",
    "-i", "1000",
    "-n", "5"
]

with open("integration_test.txt", "w") as file:
    subprocess.run(
        command,
        stdout=file,
        check=True
    )

print("Power monitoring successful.")
print("Results saved to integration_test.txt")