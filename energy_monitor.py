
import subprocess
import re
import time
import signal


class EnergyMonitor:

    def __init__(self, filename):
        self.filename = filename
        self.process = None
        self.file = None

    def start(self):

        self.file = open(self.filename, "w")

        command = [
            "sudo", "-n",
            "powermetrics",
            "--samplers", "cpu_power",
            "-i", "500"
        ]

        self.process = subprocess.Popen(
            command,
            stdout=self.file
        )

        time.sleep(0.2)

        if self.process.poll() is not None:
            self.file.close()
            raise RuntimeError(
                "Power monitoring could not start."
            )

    def stop(self):

        if self.process is not None:

            if self.process.poll() is None:
                self.process.send_signal(signal.SIGINT)

            self.process.wait()

        if self.file is not None:
            self.file.close()

        return self.calculate_energy()

    def calculate_energy(self):

        with open(self.filename, "r") as file:
            content = file.read()

        samples = re.split(
            r"\*\*\* Sampled system activity",
            content
        )[1:]

        total_energy = 0
        total_duration = 0
        cpu_energy = 0
        gpu_energy = 0
        ane_energy = 0
        sample_count = 0

        for sample in samples:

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

            if not all([
                elapsed, cpu, gpu, ane, combined
            ]):
                continue

            duration = float(elapsed.group(1)) / 1000

            cpu_energy += (
                float(cpu.group(1)) / 1000 * duration
            )

            gpu_energy += (
                float(gpu.group(1)) / 1000 * duration
            )

            ane_energy += (
                float(ane.group(1)) / 1000 * duration
            )

            total_energy += (
                float(combined.group(1)) / 1000 * duration
            )

            total_duration += duration
            sample_count += 1

        if sample_count == 0:
            raise RuntimeError(
                "No valid energy samples found."
            )

        return {
            "samples": sample_count,
            "duration_seconds": total_duration,
            "cpu_energy_j": cpu_energy,
            "gpu_energy_j": gpu_energy,
            "ane_energy_j": ane_energy,
            "combined_energy_j": total_energy,
            "average_power_w": (
                total_energy / total_duration
            ),
            "energy_wh": total_energy / 3600
        }
