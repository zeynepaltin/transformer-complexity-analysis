
import subprocess
import threading


class SudoKeepAlive:

    def __init__(self, interval=30):
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.failed = False

    def _refresh(self):

        while not self.stop_event.wait(self.interval):

            result = subprocess.run(
                ["sudo", "-n", "-v"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            if result.returncode != 0:
                self.failed = True
                print("WARNING: Sudo refresh failed.")
                break

    def start(self):

        subprocess.run(
            ["sudo", "-v"],
            check=True
        )

        self.stop_event.clear()
        self.failed = False

        self.thread = threading.Thread(
            target=self._refresh,
            daemon=True
        )

        self.thread.start()

        print("Sudo keep-alive started.")

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        print("Sudo keep-alive stopped.")
