import time
from energy_monitor import EnergyMonitor

monitor = EnergyMonitor("monitor_test.txt")

print("Energy monitoring started...")

monitor.start()

time.sleep(10)

results = monitor.stop()

print("\n===== ENERGY MONITOR TEST =====")

for key, value in results.items():
    print(f"{key}: {value}")