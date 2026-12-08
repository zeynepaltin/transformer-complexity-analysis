
import time

from sudo_keepalive import SudoKeepAlive

keepalive = SudoKeepAlive(interval=30)

keepalive.start()

try:

    for minute in range(1, 11):

        time.sleep(60)

        print(f"{minute} minute(s) completed.")

        if keepalive.failed:
            raise RuntimeError("Sudo refresh failed.")

finally:

    keepalive.stop()
