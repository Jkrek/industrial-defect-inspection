"""A fixed-size local benchmark for the synthetic Docker demo."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8080"


def inspect(i):
    name = ("scratch", "good")[i % 2]
    started = time.perf_counter()
    with urlopen(Request(BASE + "/inspect?example=" + name, data=b""), timeout=10) as res:
        row = json.load(res)
    if row["alert"] != (name == "scratch") or row["source"] != "Synthetic":
        raise RuntimeError("Unexpected response from local demo")
    return 1000 * (time.perf_counter() - started)


if __name__ == "__main__":
    for _ in range(45):
        try:
            with urlopen(BASE + "/ready", timeout=1) as r:
                if json.load(r)["ready"]:
                    break
        except OSError:
            time.sleep(1)
    else:
        raise SystemExit("Local service did not start")
    for i in range(10):
        inspect(i)
    for workers in (1, 4):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            start = time.perf_counter()
            times = sorted(pool.map(inspect, range(100)))
            elapsed = time.perf_counter() - start
            print(json.dumps(dict(workers=workers, requests=len(times), p50_ms=times[49],
                                  p95_ms=times[94], requests_per_second=len(times)/elapsed)))
