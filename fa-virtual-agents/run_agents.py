#!/usr/bin/env python3
"""
Launch, manage, or stop multiple Farmer Assistant sensor-agent containers.

Features:
- Each agent gets deterministic GPS coordinates in a grid around a base point.
- Each agent gets a persistent MAC address derived from its index.
- Modes:
    start   -> start agents once and exit
    stop    -> stop agents and exit
    manager -> start agents, then wait; on SIGTERM/SIGINT, stop agents

Intended for use from docker-compose in 'manager' mode:
- 'docker compose up' starts the runner (manager mode), which starts agents.
- 'docker compose down' sends SIGTERM to the runner, which stops all agents.
"""

import argparse
import math
import subprocess
import sys
import time
from typing import List, Tuple


def meters_to_degrees_lat(meters: float) -> float:
    return meters / 111_320.0


def meters_to_degrees_lon(meters: float, at_lat_deg: float) -> float:
    return meters / (111_320.0 * math.cos(math.radians(at_lat_deg)))


def compute_grid(
    base_lat: float,
    base_lon: float,
    base_alt: float,
    count: int,
    spacing_m: float,
) -> List[Tuple[float, float, float]]:
    """
    Compute 'count' coordinates forming a grid around (base_lat, base_lon).

    Layout:
      - row index increases northwards (lat+)
      - column index increases eastwards (lon+)
      - grid is filled row-major from (0,0).
    """
    if count <= 0:
        raise ValueError("count must be positive")

    rows = int(math.floor(math.sqrt(count)))
    if rows < 1:
        rows = 1
    cols = int(math.ceil(count / rows))

    dlat = meters_to_degrees_lat(spacing_m)
    dlon = meters_to_degrees_lon(spacing_m, base_lat)

    coords: List[Tuple[float, float, float]] = []
    for r in range(rows):
        for c in range(cols):
            if len(coords) >= count:
                break
            lat = base_lat + r * dlat
            lon = base_lon + c * dlon
            coords.append((lat, lon, base_alt))
        if len(coords) >= count:
            break

    return coords


def index_to_mac(index: int) -> str:
    """
    Deterministic, persistent MAC per agent index.

    Base = 02:FA:00:00:00:00 (locally administered, unicast)
    MAC(index) = base + index
    """
    if index < 0:
        raise ValueError("index must be non-negative")

    base_mac_int = int("02FA00000000", 16)  # 02:FA:00:00:00:00
    mac_int = base_mac_int + index
    if mac_int >= (1 << 48):
        raise ValueError("index too large for base MAC")

    octets = [(mac_int >> (8 * (5 - i))) & 0xFF for i in range(6)]
    return ":".join(f"{o:02X}" for o in octets)


def run_container(
    image: str,
    index: int,
    mqtt_uri: str,
    sensor_topic: str,
    event_prefix: str,
    gps_lat: float,
    gps_lon: float,
    gps_alt: float,
    interval: float,
    failure_rate: float,
    log_level: str,
    mac_str: str,
) -> int:
    """
    Start a single container with given parameters.

    Returns docker CLI return code.
    """
    container_name = f"fa-sensor-agent-{index}"

    cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--network",
        "host",
        image,
        f"--mac={mac_str}",
        f"--mqtt-uri={mqtt_uri}",
        f"--sensor-data-topic={sensor_topic}",
        f"--event-topic-prefix={event_prefix}",
        "--has-gps",
        f"--gps-lat={gps_lat:.6f}",
        f"--gps-lon={gps_lon:.6f}",
        f"--gps-alt={gps_alt:.2f}",
        "--has-battery-meter",
        "--has-relay",
        "--accept-external-commands",
        f"--publish-interval={interval}",
        f"--failure-rate={failure_rate}",
        f"--log-level={log_level}",
    ]

    print(f"\n[+] Starting container {container_name}")
    print("    MAC:", mac_str)
    print("    GPS:", f"lat={gps_lat:.6f}", f"lon={gps_lon:.6f}", f"alt={gps_alt:.2f}")
    print("    CMD:", " ".join(cmd))

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(f"[!] Failed to start {container_name}: rc={proc.returncode}", file=sys.stderr)
        if proc.stdout:
            print("[docker stdout]", proc.stdout, file=sys.stderr)
        if proc.stderr:
            print("[docker stderr]", proc.stderr, file=sys.stderr)
    else:
        cid = proc.stdout.strip()
        print(f"[+] {container_name} started, container ID: {cid}")

    return proc.returncode


def stop_container(index: int) -> int:
    """
    Gracefully stop and remove a single container.

    This uses:
      docker stop fa-sensor-agent-<index>
      docker rm   fa-sensor-agent-<index>

    Returns non-zero if stop or rm failed.
    """
    container_name = f"fa-sensor-agent-{index}"
    rc_total = 0

    print(f"\n[-] Stopping container {container_name}")

    cmd_stop = ["docker", "stop", container_name]
    proc_stop = subprocess.run(cmd_stop, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc_stop.returncode != 0:
        rc_total = proc_stop.returncode
        print(
            f"[!] docker stop {container_name} failed: rc={proc_stop.returncode}",
            file=sys.stderr,
        )
        if proc_stop.stdout:
            print("[docker stdout]", proc_stop.stdout, file=sys.stderr)
        if proc_stop.stderr:
            print("[docker stderr]", proc_stop.stderr, file=sys.stderr)
    else:
        print(f"[+] docker stop {container_name}: {proc_stop.stdout.strip()}")

    cmd_rm = ["docker", "rm", container_name]
    proc_rm = subprocess.run(cmd_rm, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc_rm.returncode != 0:
        rc_total = proc_rm.returncode or rc_total
        print(
            f"[!] docker rm {container_name} failed: rc={proc_rm.returncode}",
            file=sys.stderr,
        )
        if proc_rm.stdout:
            print("[docker stdout]", proc_rm.stdout, file=sys.stderr)
        if proc_rm.stderr:
            print("[docker stderr]", proc_rm.stderr, file=sys.stderr)
    else:
        print(f"[+] docker rm {container_name}: {proc_rm.stdout.strip()}")

    return rc_total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or stop multiple FA sensor agents with unique GPS coordinates and persistent MACs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["start", "stop", "manager"],
        default="start",
        help="Operation mode: start agents, stop them, or manage (start + signal-driven stop)",
    )
    parser.add_argument(
        "--image",
        default="fa-sensor-agent:latest",
        help="Docker image name for the sensor agent (used in start/manager mode)",
    )
    parser.add_argument(
        "--mqtt-uri",
        default="mqtt://10.20.30.2:1883",
        help="MQTT broker URI passed to sensor-agent.py (start/manager mode)",
    )
    parser.add_argument(
        "--sensor-topic",
        default="/sensors/data",
        help="MQTT topic for sensor data (start/manager mode)",
    )
    parser.add_argument(
        "--event-prefix",
        default="/sensors/events",
        help="MQTT topic prefix for control/events (final topic is <prefix>/<node_id>) (start/manager mode)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of agents (containers) to start/stop",
    )
    parser.add_argument(
        "--spacing-m",
        type=float,
        default=10.0,
        help="Spacing between sensors in metres (both N-S and E-W) (start/manager mode)",
    )
    parser.add_argument(
        "--base-lat",
        type=float,
        default=40.18,
        help="Base latitude of orchard (starting point of grid) (start/manager mode)",
    )
    parser.add_argument(
        "--base-lon",
        type=float,
        default=44.51,
        help="Base longitude of orchard (starting point of grid) (start/manager mode)",
    )
    parser.add_argument(
        "--base-alt",
        type=float,
        default=1050.0,
        help="Base altitude of orchard in metres (start/manager mode)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=20.0,
        help="Publish interval (seconds) for each agent (start/manager mode)",
    )
    parser.add_argument(
        "--failure-rate",
        type=float,
        default=0.05,
        help="Sensor failure probability [0..1] (start/manager mode)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level inside the sensor agent (start/manager mode)",
    )

    return parser.parse_args()


def start_agents(args: argparse.Namespace) -> int:
    try:
        coords = compute_grid(
            base_lat=args.base_lat,
            base_lon=args.base_lon,
            base_alt=args.base_alt,
            count=args.count,
            spacing_m=args.spacing_m,
        )
    except Exception as exc:
        print(f"Error computing grid: {exc}", file=sys.stderr)
        return 1

    print(
        f"Computed {len(coords)} positions for {args.count} agents "
        f"around base lat={args.base_lat:.6f}, lon={args.base_lon:.6f}, "
        f"spacing={args.spacing_m} m"
    )

    for idx, (lat, lon, alt) in enumerate(coords):
        mac_str = index_to_mac(idx)
        print(
            f"  agent #{idx}: MAC={mac_str}, lat={lat:.6f}, lon={lon:.6f}, alt={alt:.2f}"
        )

    overall_rc = 0
    for idx, (lat, lon, alt) in enumerate(coords):
        mac_str = index_to_mac(idx)
        rc = run_container(
            image=args.image,
            index=idx,
            mqtt_uri=args.mqtt_uri,
            sensor_topic=args.sensor_topic,
            event_prefix=args.event_prefix,
            gps_lat=lat,
            gps_lon=lon,
            gps_alt=alt,
            interval=args.interval,
            failure_rate=args.failure_rate,
            log_level=args.log_level,
            mac_str=mac_str,
        )
        if rc != 0:
            overall_rc = rc

    if overall_rc != 0:
        print(
            "\nSome containers failed to start. Check the error messages above.",
            file=sys.stderr,
        )
    else:
        print("\nAll agents started successfully.")

    return overall_rc


def stop_agents(args: argparse.Namespace) -> int:
    print(f"Stopping up to {args.count} agents (fa-sensor-agent-0 .. fa-sensor-agent-{args.count - 1})")
    overall_rc = 0
    for idx in range(args.count):
        rc = stop_container(idx)
        if rc != 0:
            overall_rc = rc
    if overall_rc != 0:
        print(
            "\nSome containers failed to stop or remove. Check the error messages above.",
            file=sys.stderr,
        )
    else:
        print("\nAll requested agents stopped (or already gone).")
    return overall_rc


def main() -> None:
    args = parse_args()

    if args.mode == "stop":
        rc = stop_agents(args)
        sys.exit(rc)

    if args.mode == "start":
        rc = start_agents(args)
        sys.exit(rc)

    # mode == "manager"
    rc_start = start_agents(args)
    if rc_start != 0:
        sys.exit(rc_start)

    # Install signal handlers to stop agents on docker-compose down.
    import signal  # imported here to keep global imports minimal

    stop_requested = {"flag": False}

    def _handler(signum, _frame) -> None:
        print(f"\n[manager] Caught signal {signum}, stopping agents...")
        stop_requested["flag"] = True

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    print("[manager] Agents started; waiting for SIGTERM/SIGINT to stop them.")

    try:
        while not stop_requested["flag"]:
            time.sleep(1.0)
    except Exception as exc:
        print(f"[manager] Exception in wait loop: {exc}", file=sys.stderr)
        stop_requested["flag"] = True

    rc_stop = stop_agents(args)
    sys.exit(rc_stop)


if __name__ == "__main__":
    main()
