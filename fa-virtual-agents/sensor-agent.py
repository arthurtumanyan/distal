#!/usr/bin/env python3
"""
Farmer Assistant sensor node simulator with event-driven soil dynamics and external commands.

This script emulates the behaviour of the ESP-IDF-based AgroClient node:

- node_id is the 6-byte MAC address of the ESP, formatted as 12 hex chars, like firmware
  (e.g., "3C6105761530" from esp_efuse_mac_get_default()).
- Generates synthetic 7-in-1 sensor readings (moisture, temperature, N, P, K, EC, pH).
- Optionally includes battery voltage, internal temperature and GPS coordinates.
- Publishes JSON payloads to an MQTT broker on the same topic as the firmware
  (default: /sensors/data).
- Emits "sensor_failure" frames with a given probability, mimicking firmware behaviour.
- Accepts "events" (watering, fertilization) and "commands" (OPEN_RELAY-1, RESTART, ...)
  on a configurable topic prefix, following the firmware commands.c logic.

Multiple instances of this script can be run in parallel with different MAC addresses.
"""

import argparse
import json
import logging
import math
import random
import re
import ssl
import sys
import time
from dataclasses import dataclass
from queue import Queue, Empty
from typing import Optional, Tuple, Dict, Any, List
from urllib.parse import urlparse

import paho.mqtt.client as mqtt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FeaturesConfig:
    """
    Matches the "features" flags in the ESP-IDF AgroClient firmware.
    """
    autonomous: bool = False
    has_gps: bool = False
    has_battery_meter: bool = False
    accept_external_commands: bool = False
    has_relay: bool = False


@dataclass
class GPSConfig:
    """
    Fixed GPS coordinates for a node, to match firmware behaviour.
    """
    is_valid: bool
    latitude: float
    longitude: float
    altitude: float


@dataclass
class SensorRanges:
    """
    Plausible ranges for pseudo-realistic sensor data generation.

    Defaults are tuned for non-saline, slightly alkaline volcanic loam
    soils typical for Armenian highlands orchards.
    """
    moisture: Tuple[float, float] = (8.0, 45.0)        # %
    temperature: Tuple[float, float] = (-10.0, 35.0)   # °C (soil near surface)
    n: Tuple[float, float] = (20.0, 400.0)             # mg/kg-ish
    p: Tuple[float, float] = (10.0, 200.0)
    k: Tuple[float, float] = (50.0, 800.0)
    ec: Tuple[float, float] = (200.0, 3000.0)          # µS/cm
    ph: Tuple[float, float] = (6.5, 8.3)
    battery_voltage: Tuple[float, float] = (3.5, 4.2)  # V
    internal_temp: Tuple[float, float] = (20.0, 60.0)  # °C


@dataclass
class BatteryState:
    """
    Very simple Li-ion battery model:

    - Starts near full.
    - Discharges slowly over days.
    - Only a few mV of jitter between samples.
    """
    voltage: float
    min_voltage: float
    max_voltage: float
    discharge_v_per_day: float

    @classmethod
    def from_ranges(cls, ranges: SensorRanges) -> "BatteryState":
        v_min, v_max = ranges.battery_voltage
        # Start close to full, but not exactly at max
        start = v_max - 0.03 - random.uniform(0.0, 0.07)
        start = clamp(start, v_min, v_max)
        # ~60 mV per day discharge gives realistic multi-day drift
        return cls(
            voltage=start,
            min_voltage=v_min,
            max_voltage=v_max,
            discharge_v_per_day=0.06,
        )

    def step(self, dt_seconds: float) -> None:
        dt_days = dt_seconds / 86400.0
        self.voltage -= self.discharge_v_per_day * dt_days
        # Sensor-level noise: a couple of mV, not hundreds
        self.voltage += random.uniform(-0.003, 0.003)
        self.voltage = clamp(self.voltage, self.min_voltage, self.max_voltage)


def estimate_env_soil_temperature(timestamp: int) -> float:
    """
    Approximate near-surface soil temperature for Armenian highlands
    using a simple seasonal + diurnal model.
    """
    t = time.localtime(timestamp)
    doy = t.tm_yday
    hour = t.tm_hour + t.tm_min / 60.0

    # Seasonal: cold winters, warm summers.
    # Mean ~10 °C, amplitude ~11 °C, peak around early August (day ~220).
    seasonal_mean = 10.0
    seasonal_amp = 11.0
    seasonal = seasonal_mean + seasonal_amp * math.sin(
        2.0 * math.pi * (doy - 220.0) / 365.0
    )

    # Daily: amplitude ~3 °C, warmest mid-afternoon (~15:00).
    daily_amp = 3.0
    daily = daily_amp * math.sin(2.0 * math.pi * (hour - 15.0) / 24.0)

    # Soil is buffered vs air → reduce daily swings.
    temp = seasonal + 0.7 * daily
    return temp


def compute_ec_from_npk_and_moisture(
    n: float,
    p: float,
    k: float,
    moisture: float,
    ranges: SensorRanges,
) -> float:
    """
    Heuristic mapping from total NPK and moisture to bulk EC (µS/cm).

    - Higher total dissolved nutrients → higher EC.
    - Drier soil concentrates ions in pore water → higher EC.
    - Tuned to keep typical orchard soils in ~300–1500 µS/cm.
    """
    ec_min, ec_max = ranges.ec
    m = clamp(moisture, ranges.moisture[0], ranges.moisture[1])

    total_npk = max(n + p + k, 0.0)  # mg/kg-ish
    # Relative concentration index; around 1.0 for moderate fertility.
    concentration_index = (total_npk / 300.0) * (30.0 / max(m, 5.0))

    base_ec = 300.0  # non-saline orchard baseline in µS/cm
    extra_ec = 200.0 * concentration_index
    ec = base_ec + extra_ec
    return clamp(ec, ec_min, ec_max)


def estimate_internal_temp(cfg: "SimulatorConfig", soil: "SoilState", timestamp: int) -> float:
    """
    Approximate ESP32 internal temperature in a small enclosure.

    We assume the chip runs a few °C above soil/ambient, with very small jitter.
    """
    env_temp = estimate_env_soil_temperature(timestamp)
    base = max(env_temp, soil.temperature) + 3.0
    t_min, t_max = cfg.sensor_ranges.internal_temp
    base = clamp(base, t_min, t_max)
    base += random.uniform(-0.3, 0.3)
    return clamp(base, t_min, t_max)


@dataclass
class SoilState:
    moisture: float
    temperature: float
    n: float
    p: float
    k: float
    ec: float
    ph: float

    @classmethod
    def from_ranges(cls, ranges: SensorRanges) -> "SoilState":
        """
        Initialize a quasi-realistic orchard soil profile for Armenian highlands.
        """
        now = int(time.time())
        temp = estimate_env_soil_temperature(now)

        moisture = clamp(0.7 * ranges.moisture[1], ranges.moisture[0], ranges.moisture[1])

        # Moderate fertility level
        n = clamp(120.0, ranges.n[0], ranges.n[1])
        p = clamp(50.0, ranges.p[0], ranges.p[1])
        k = clamp(180.0, ranges.k[0], ranges.k[1])

        ph = clamp(7.5, ranges.ph[0], ranges.ph[1])
        ec = compute_ec_from_npk_and_moisture(n, p, k, moisture, ranges)

        return cls(
            moisture=moisture,
            temperature=temp,
            n=n,
            p=p,
            k=k,
            ec=ec,
            ph=ph,
        )

    def reset(self, ranges: SensorRanges) -> None:
        """
        Soft 'restart': reset soil state to a realistic baseline.
        """
        new_state = SoilState.from_ranges(ranges)
        self.moisture = new_state.moisture
        self.temperature = new_state.temperature
        self.n = new_state.n
        self.p = new_state.p
        self.k = new_state.k
        self.ec = new_state.ec
        self.ph = new_state.ph

    def step(
        self,
        dt_seconds: float,
        ranges: SensorRanges,
        timestamp: int,
    ) -> None:
        """
        Advance soil state by dt_seconds.

        Dynamics are intentionally slow and monotonic:

        - Moisture decreases from evapotranspiration, driven by temperature.
        - N, P, K decay very slowly (uptake / leaching).
        - EC is derived from NPK and moisture (higher salts & drier -> higher EC).
        - pH slowly reverts towards a slightly alkaline baseline.
        """
        dt_hours = dt_seconds / 3600.0
        dt_days = dt_seconds / 86400.0

        # Temperature: relax towards seasonal+diurnal soil temperature
        env_temp = estimate_env_soil_temperature(timestamp)

        # Time constant ~12 h for soil temperature to follow environment
        revert_per_hour = 1.0 / 12.0
        self.temperature += -revert_per_hour * (self.temperature - env_temp) * dt_hours
        self.temperature = clamp(self.temperature, ranges.temperature[0], ranges.temperature[1])

        # Moisture: evapotranspiration proportional to temperature
        base_evap_per_day = 0.7  # %-points/day around 15 °C
        temp_factor = 1.0 + 0.04 * (self.temperature - 15.0)
        temp_factor = clamp(temp_factor, 0.3, 3.0)
        evap_per_day = base_evap_per_day * temp_factor

        # When already dry, evaporation slows down
        if self.moisture < 15.0:
            evap_per_day *= 0.5

        self.moisture -= evap_per_day * dt_days
        self.moisture = clamp(self.moisture, ranges.moisture[0], ranges.moisture[1])

        # NPK: very slow uptake/leaching (fractions per day)
        decay_n_per_day = 0.0025
        decay_p_per_day = 0.0015
        decay_k_per_day = 0.0030

        self.n *= (1.0 - decay_n_per_day * dt_days)
        self.p *= (1.0 - decay_p_per_day * dt_days)
        self.k *= (1.0 - decay_k_per_day * dt_days)

        self.n = clamp(self.n, ranges.n[0], ranges.n[1])
        self.p = clamp(self.p, ranges.p[0], ranges.p[1])
        self.k = clamp(self.k, ranges.k[0], ranges.k[1])

        # EC derived from total NPK and moisture
        self.ec = compute_ec_from_npk_and_moisture(self.n, self.p, self.k, self.moisture, ranges)

        # pH: mean-revert slowly towards baseline (slightly alkaline)
        baseline_ph = 7.5
        ph_revert_per_day = 1.0 / 365.0  # timescale ~1 year
        self.ph += -ph_revert_per_day * (self.ph - baseline_ph) * dt_days
        self.ph = clamp(self.ph, ranges.ph[0], ranges.ph[1])

    def apply_watering(self, amount: float, ranges: SensorRanges) -> None:
        """
        Apply a watering/irrigation event.

        `amount` is a dimensionless intensity; 1.0 corresponds to a moderate
        irrigation that raises volumetric moisture by about 4 %-points.
        """
        m_min, m_max = ranges.moisture
        # Map amount in [0, ~5] -> delta moisture in [0, ~20] %-points
        scaled = clamp(amount, 0.0, 5.0)
        delta_m = 4.0 * scaled
        self.moisture = clamp(self.moisture + delta_m, m_min, m_max)

        # After watering, EC is recomputed from NPK and the new moisture.
        self.ec = compute_ec_from_npk_and_moisture(self.n, self.p, self.k, self.moisture, ranges)

    def apply_fertilization(
        self,
        n_add: float,
        p_add: float,
        k_add: float,
        ranges: SensorRanges,
    ) -> None:
        """
        Apply a fertilization event.

        `n_add`, `p_add`, `k_add` are increments in mg/kg-like units,
        typically on the order of a few tens to a few hundreds.
        """
        self.n = clamp(self.n + n_add, ranges.n[0], ranges.n[1])
        self.p = clamp(self.p + p_add, ranges.p[0], ranges.p[1])
        self.k = clamp(self.k + k_add, ranges.k[0], ranges.k[1])

        # More nutrients -> higher EC, but still moisture dependent.
        self.ec = compute_ec_from_npk_and_moisture(self.n, self.p, self.k, self.moisture, ranges)

        # Most nitrogen fertilizers used in orchards are mildly acidifying.
        # Apply a small pH drop, then clamp.
        self.ph = clamp(self.ph - 0.05, ranges.ph[0], ranges.ph[1])


@dataclass
class RelaysState:
    """
    Simulated relay state.

    Firmware only toggles GPIOs; it does not report relay state in sensor JSON.
    We keep the state for logging only.
    """
    relays: List[bool]

    @classmethod
    def with_relays(cls, has_relay: bool, count: int = 1) -> "RelaysState":
        if not has_relay or count <= 0:
            return cls(relays=[])
        return cls(relays=[False] * count)

    def set_relay(self, idx: int, on: bool) -> None:
        if 0 <= idx < len(self.relays):
            self.relays[idx] = on

    def get_relay(self, idx: int) -> Optional[bool]:
        if 0 <= idx < len(self.relays):
            return self.relays[idx]
        return None


@dataclass
class SimulatorConfig:
    """
    Configuration of a simulated node instance.
    """
    node_id: str
    mac_int: int
    mqtt_uri: str
    mqtt_username: Optional[str]
    mqtt_password: Optional[str]
    sensor_data_topic: str
    event_topic_prefix: Optional[str]
    features: FeaturesConfig
    gps: GPSConfig
    sensor_ranges: SensorRanges
    publish_interval: float
    failure_rate: float
    rssi_range: Tuple[int, int]
    use_tls: bool
    insecure_tls: bool
    keepalive: int = 60
    last_will_topic: Optional[str] = None
    last_will_message: Optional[str] = None
    has_internal_temp: bool = False

    def validate(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must be non-empty")
        if not re.fullmatch(r"[0-9A-F]{12}", self.node_id):
            raise ValueError("node_id must be exactly 12 hex characters (MAC address)")
        if self.publish_interval <= 0:
            raise ValueError("publish interval must be positive")
        if not (0.0 <= self.failure_rate <= 1.0):
            raise ValueError("failure_rate must be between 0 and 1")
        rssi_min, rssi_max = self.rssi_range
        if rssi_min > rssi_max:
            raise ValueError("invalid rssi_range")
        if not self.sensor_data_topic:
            raise ValueError("sensor_data_topic must be non-empty")

        parsed = urlparse(self.mqtt_uri)
        if parsed.scheme not in ("mqtt", "mqtts", "tcp", "ssl", "ws", "wss"):
            raise ValueError(f"Unsupported MQTT URI scheme: {parsed.scheme!r}")

        if (parsed.scheme in ("mqtts", "ssl", "wss")) != self.use_tls:
            logging.warning(
                "MQTT URI scheme (%s) and use_tls=%s look inconsistent",
                parsed.scheme,
                self.use_tls,
            )


# ---------------------------------------------------------------------------
# MAC helpers
# ---------------------------------------------------------------------------

def parse_mac(mac_str: str) -> int:
    """
    Parse MAC string in "3C6105761530" or "3C:61:05:76:15:30" format into 48-bit int.
    """
    s = mac_str.strip().upper().replace(":", "").replace("-", "")
    if not re.fullmatch(r"[0-9A-F]{12}", s):
        raise ValueError(f"Invalid MAC format: {mac_str!r}")
    return int(s, 16)


def mac_to_colon(mac_int: int) -> str:
    """
    Format 48-bit int as colon-separated MAC ("3C:61:05:76:15:30").
    """
    return ":".join(f"{(mac_int >> (8 * i)) & 0xFF:02X}" for i in reversed(range(6)))


def generate_random_mac(seed: Optional[int] = None) -> int:
    """
    Generate a random 48-bit MAC (locally administered unicast).
    """
    if seed is not None:
        rnd = random.Random(seed)
        mac = rnd.getrandbits(48)
    else:
        mac = random.getrandbits(48)

    # Locally administered (bit1 of first byte = 1), unicast (bit0 = 0)
    first_byte = (mac >> 40) & 0xFF
    first_byte = (first_byte | 0b00000010) & 0b11111110
    mac = (mac & ((1 << 40) - 1)) | (first_byte << 40)
    return mac


# ---------------------------------------------------------------------------
# MQTT client wrapper + error type
# ---------------------------------------------------------------------------

class MQTTConnectError(RuntimeError):
    """Fatal MQTT connection error that should stop the simulator."""


class MQTTClient:
    """
    Small wrapper around paho-mqtt to publish sensor data and receive events.

    We use topics compatible with the firmware:

      - sensor data topic: cfg.sensor_data_topic, e.g. "/sensors/data"
      - events/commands topic: "{event_topic_prefix}/{node_id}", e.g. "/events/3C6105761530"

    Events are put into an internal queue as dicts for the simulator loop to process.

    NOTE: we use the explicit loop() API (no loop_start thread) to avoid
    background thread stack traces and keep shutdown clean.
    """

    def __init__(self, cfg: SimulatorConfig, event_queue: Queue) -> None:
        self.cfg = cfg
        self.event_queue = event_queue

        self.client = mqtt.Client(client_id=f"fa-simulator-{cfg.node_id}")
        self.client.enable_logger(logging.getLogger("mqtt"))

        # Configure username/password if provided
        if cfg.mqtt_username:
            self.client.username_pw_set(cfg.mqtt_username, cfg.mqtt_password or None)

        # TLS if needed
        if cfg.use_tls:
            self.client.tls_set(cert_reqs=ssl.CERT_REQUIRED)
            if cfg.insecure_tls:
                self.client.tls_insecure_set(True)

        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect

        parsed = urlparse(cfg.mqtt_uri)
        self.broker_host = parsed.hostname or "localhost"
        self.broker_port = parsed.port or (8883 if cfg.use_tls else 1883)

        # Last Will, if configured
        if cfg.last_will_topic and cfg.last_will_message is not None:
            self.client.will_set(
                cfg.last_will_topic,
                payload=cfg.last_will_message.encode("utf-8"),
                qos=1,
                retain=False,
            )

        # Initial connection: if it fails, we treat it as fatal and let caller handle.
        self._connect()

    # ------------------------- MQTT callbacks -------------------------

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: Dict[str, Any], rc: int) -> None:
        if rc == 0:
            logging.info("Connected to MQTT broker %s:%s", self.broker_host, self.broker_port)
        else:
            logging.error(
                "MQTT broker %s:%s returned non-zero CONNACK rc=%s",
                self.broker_host,
                self.broker_port,
                rc,
            )

        # Subscribe to events/commands if enabled
        if self.cfg.features.accept_external_commands and self.cfg.event_topic_prefix:
            topic = f"{self.cfg.event_topic_prefix}/{self.cfg.node_id}"
            logging.info("Subscribing to events topic: %s", topic)
            self.client.subscribe(topic, qos=1)

    def _on_disconnect(self, client: mqtt.Client, userdata: Any, rc: int) -> None:
        logging.warning("Disconnected from MQTT broker (rc=%s)", rc)

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        topic = msg.topic
        payload = msg.payload.decode("utf-8", errors="replace")
        logging.info("Received MQTT message on %s: %s", topic, payload)

        # Parse events to the queue
        evt = self._parse_event_message(topic, payload)
        if evt is not None:
            logging.info("Enqueued event: %r", evt)
            self.event_queue.put(evt)

    # ------------------------- Connection helpers -------------------------

    @property
    def is_connected(self) -> bool:
        return self.client.is_connected()

    def _connect(self) -> None:
        logging.info(
            "Connecting to MQTT broker: uri=%s -> host=%s port=%s",
            self.cfg.mqtt_uri,
            self.broker_host,
            self.broker_port,
        )
        while True:
            try:
                self.client.connect(self.broker_host, self.broker_port, keepalive=self.cfg.keepalive)
                logging.info("TCP connection established to %s:%s", self.broker_host, self.broker_port)
                # connect() only sends CONNECT. is_connected() turns true once the
                # CONNACK has been read, and on_connect (which subscribes to the
                # events topic) runs from the network loop, so drive it until then.
                deadline = time.monotonic() + self.cfg.keepalive
                while not self.client.is_connected() and time.monotonic() < deadline:
                    if self.client.loop(timeout=0.5) != mqtt.MQTT_ERR_SUCCESS:
                        break
                if self.client.is_connected():
                    return
                raise ConnectionError("broker did not accept the MQTT connection")
            except Exception as e:
                logging.error(
                    "MQTT connection to %s:%s failed: %s. Retrying in 5s...",
                    self.broker_host,
                    self.broker_port,
                    e
                )
                time.sleep(5)


    def stop(self) -> None:
        logging.info("Stopping MQTT client")
        try:
            self.client.disconnect()
        except Exception as e:
            logging.error("Error while disconnecting MQTT client: %s", e)

    def loop(self, timeout: float = 0.1) -> None:
        """
        Drive the MQTT network loop once.

        Should be called periodically by the simulator loop.
        """
        if not self.is_connected:
            return

        try:
            self.client.loop(timeout=timeout)
        except Exception as e:
            logging.error("MQTT network loop error: %s", e)


    # ------------------------- Publish helper -------------------------

    def publish(self, topic: str, payload: str) -> None:
        if not self.is_connected:
            logging.warning("MQTT not connected, attempting reconnect...")
            try:
                self._connect()
            except MQTTConnectError as e:
                logging.error("Re-connect to MQTT broker failed: %s", e)
                # Do not crash the simulator, just skip this publish.
                return

        logging.debug("Publishing to %s: %s", topic, payload)
        try:
            self.client.publish(topic, payload, qos=1, retain=False)
        except Exception as e:
            logging.error("Failed to publish MQTT message: %s", e)

    # ------------------------- Event parsing -------------------------

    def _parse_event_message(self, topic: str, payload: str) -> Optional[Dict[str, Any]]:
        """
        Parse incoming messages into event dicts that the simulator can consume.

        Supported events:

        1. JSON:

            {"type": "watering", "amount": 1.0}
            {"event": "watering", "amount": 1.0}
            {"type": "fertilization", "n": 150.0, "p": 80.0, "k": 120.0}
            {"type": "relay", "relay_index": 0, "on": true, "command": "OPEN_RELAY-1"}
            {"type": "restart"}

        2. Legacy string commands:

            OPEN_RELAY-1
            CLOSE_RELAY-1
            RESTART
        """
        payload = payload.strip()
        if not payload:
            return None

        # JSON event
        if payload.startswith("{") and payload.endswith("}"):
            try:
                evt = json.loads(payload)
            except json.JSONDecodeError:
                logging.warning("Invalid JSON payload: %r", payload)
                return None
            if isinstance(evt, dict):
                # Normalise alternative key "event" -> "type" for compatibility
                if "type" not in evt and "event" in evt:
                    evt = dict(evt)
                    evt["type"] = evt["event"]
                return evt

        # Legacy string commands
        if payload.upper() == "RESTART":
            return {"type": "restart"}

        # Relay commands: OPEN_RELAY-1, CLOSE_RELAY-1
        m = re.fullmatch(r"(OPEN_RELAY|CLOSE_RELAY)-(\d+)", payload.upper())
        if m:
            cmd, idx_str = m.groups()
            relay_index = int(idx_str) - 1
            on = cmd == "OPEN_RELAY"
            return {
                "type": "relay",
                "relay_index": relay_index,
                "on": on,
                "command": payload,
            }

        logging.warning("Unknown event payload, ignoring: %r", payload)
        return None


# ---------------------------------------------------------------------------
# JSON payload builders
# ---------------------------------------------------------------------------

def build_features_dict(features: FeaturesConfig) -> Dict[str, Any]:
    # Matches write_features_json() structure from sensors.c
    return {
        "features": {
            "autonomous": bool(features.autonomous),
            "has_gps": bool(features.has_gps),
            "has_battery_meter": bool(features.has_battery_meter),
            "accept_external_commands": bool(features.accept_external_commands),
            "has_relay": bool(features.has_relay),
        }
    }


def build_success_payload(
    cfg: SimulatorConfig,
    timestamp: int,
    rssi: int,
    soil: SoilState,
    battery_state: Optional[BatteryState],
) -> Dict[str, Any]:
    ranges = cfg.sensor_ranges

    # Add small sensor noise on top of smooth soil state.
    moisture = clamp(
        soil.moisture + random.uniform(-0.2, 0.2),
        ranges.moisture[0],
        ranges.moisture[1],
    )
    temperature = clamp(
        soil.temperature + random.uniform(-0.1, 0.1),
        ranges.temperature[0],
        ranges.temperature[1],
    )

    # For cheap 7-in-1 sensors NPK readings are essentially correlated with EC.
    # Keep underlying state smooth, add only small relative noise.
    def noisy_nutrient(value: float, rel_noise: float, low: float, high: float) -> float:
        span = abs(value) * rel_noise
        return clamp(value + random.uniform(-span, span), low, high)

    n = noisy_nutrient(soil.n, 0.02, ranges.n[0], ranges.n[1])
    p = noisy_nutrient(soil.p, 0.03, ranges.p[0], ranges.p[1])
    k = noisy_nutrient(soil.k, 0.02, ranges.k[0], ranges.k[1])

    ec = clamp(
        soil.ec + random.uniform(-0.02 * max(soil.ec, 1.0), 0.02 * max(soil.ec, 1.0)),
        ranges.ec[0],
        ranges.ec[1],
    )
    ph = clamp(
        soil.ph + random.uniform(-0.02, 0.02),
        ranges.ph[0],
        ranges.ph[1],
    )

    payload: Dict[str, Any] = {
        "node_id": cfg.node_id,
        "internal_timestamp": timestamp,
        "moisture": round(moisture, 2),
        "temperature": round(temperature, 2),
        "n": int(round(n)),
        "p": int(round(p)),
        "k": int(round(k)),
        "ec": int(round(ec)),
        "ph": round(ph, 2),
        "sensor_failure": 0,
        "rssi": int(rssi),
    }

    if cfg.features.has_battery_meter and battery_state is not None:
        payload["battery_voltage"] = round(battery_state.voltage, 3)

    if cfg.has_internal_temp:
        it = estimate_internal_temp(cfg, soil, timestamp)
        payload["internal_temp"] = round(it, 2)

    if cfg.gps.is_valid:
        payload["node_pos"] = {
            "latitude": float(cfg.gps.latitude),
            "longitude": float(cfg.gps.longitude),
            "altitude": float(cfg.gps.altitude),
        }

    payload.update(build_features_dict(cfg.features))
    return payload


def build_failure_payload(
    cfg: SimulatorConfig,
    timestamp: int,
    rssi: int,
    soil: SoilState,
    battery_state: Optional[BatteryState],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "node_id": cfg.node_id,
        "internal_timestamp": timestamp,
        "sensor_failure": 1,
        "rssi": int(rssi),
        "msg": "Sensor failure or missing",
    }

    if cfg.features.has_battery_meter and battery_state is not None:
        payload["battery_voltage"] = round(battery_state.voltage, 3)

    if cfg.has_internal_temp:
        it = estimate_internal_temp(cfg, soil, timestamp)
        payload["internal_temp"] = round(it, 2)

    if cfg.gps.is_valid:
        payload["node_pos"] = {
            "latitude": float(cfg.gps.latitude),
            "longitude": float(cfg.gps.longitude),
            "altitude": float(cfg.gps.altitude),
        }

    payload.update(build_features_dict(cfg.features))
    return payload


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------

def run_simulator(cfg: SimulatorConfig) -> None:
    cfg.validate()

    event_queue: Queue = Queue()
    mqtt_client = MQTTClient(cfg, event_queue)

    soil = SoilState.from_ranges(cfg.sensor_ranges)
    relays = RelaysState.with_relays(cfg.features.has_relay)
    battery_state: Optional[BatteryState] = (
        BatteryState.from_ranges(cfg.sensor_ranges)
        if cfg.features.has_battery_meter
        else None
    )

    logging.info(
        "Starting simulator for node_id=%s (MAC=%s), topic=%s, interval=%.1fs, "
        "failure_rate=%.2f, event_topic_prefix=%s, has_relay=%s, accepts_commands=%s",
        cfg.node_id,
        mac_to_colon(cfg.mac_int),
        cfg.sensor_data_topic,
        cfg.publish_interval,
        cfg.failure_rate,
        cfg.event_topic_prefix,
        cfg.features.has_relay,
        cfg.features.accept_external_commands,
    )

    try:
        while True:
            timestamp = int(time.time())
            rssi = random.randint(cfg.rssi_range[0], cfg.rssi_range[1])

            # Apply any pending control events (watering / fertilization / relays / restart)
            while True:
                try:
                    evt = event_queue.get_nowait()
                except Empty:
                    break

                evt_type = evt.get("type")
                if evt_type == "watering":
                    amount = float(evt.get("amount", 1.0))
                    logging.info(
                        "Applying watering event for node_id=%s: amount=%s "
                        "(before: moisture=%.2f N=%.1f P=%.1f K=%.1f EC=%.1f pH=%.2f)",
                        cfg.node_id,
                        amount,
                        soil.moisture,
                        soil.n,
                        soil.p,
                        soil.k,
                        soil.ec,
                        soil.ph,
                    )
                    soil.apply_watering(amount, cfg.sensor_ranges)
                    logging.info(
                        "After watering event for node_id=%s: moisture=%.2f "
                        "N=%.1f P=%.1f K=%.1f EC=%.1f pH=%.2f",
                        cfg.node_id,
                        soil.moisture,
                        soil.n,
                        soil.p,
                        soil.k,
                        soil.ec,
                        soil.ph,
                    )

                elif evt_type == "fertilization":
                    n_add = float(evt.get("n", 150.0))
                    p_add = float(evt.get("p", 80.0))
                    k_add = float(evt.get("k", 120.0))
                    logging.info(
                        "Applying fertilization event for node_id=%s: "
                        "dN=%.1f dP=%.1f dK=%.1f "
                        "(before: moisture=%.2f N=%.1f P=%.1f K=%.1f EC=%.1f pH=%.2f)",
                        cfg.node_id,
                        n_add,
                        p_add,
                        k_add,
                        soil.moisture,
                        soil.n,
                        soil.p,
                        soil.k,
                        soil.ec,
                        soil.ph,
                    )
                    soil.apply_fertilization(n_add, p_add, k_add, cfg.sensor_ranges)
                    logging.info(
                        "After fertilization event for node_id=%s: moisture=%.2f "
                        "N=%.1f P=%.1f K=%.1f EC=%.1f pH=%.2f",
                        cfg.node_id,
                        soil.moisture,
                        soil.n,
                        soil.p,
                        soil.k,
                        soil.ec,
                        soil.ph,
                    )

                elif evt_type == "relay":
                    relay_index = int(evt.get("relay_index", -1))
                    on = bool(evt.get("on", False))
                    state_before = relays.get_relay(relay_index)
                    logging.info(
                        "Applying relay command for node_id=%s: command=%s "
                        "relay_index=%d target_state=%s current_state=%s",
                        cfg.node_id,
                        evt.get("command"),
                        relay_index,
                        "ON" if on else "OFF",
                        "ON" if state_before else "OFF",
                    )
                    relays.set_relay(relay_index, on)
                    state_after = relays.get_relay(relay_index)
                    logging.info(
                        "Relay state after command for node_id=%s: relay_index=%d state=%s",
                        cfg.node_id,
                        relay_index,
                        "ON" if state_after else "OFF",
                    )

                elif evt_type == "restart":
                    logging.info(
                        "Applying RESTART command for node_id=%s: "
                        "resetting simulated state (soil, relays)",
                        cfg.node_id,
                    )
                    soil.reset(cfg.sensor_ranges)
                    relays = RelaysState.with_relays(cfg.features.has_relay)
                    logging.info(
                        "After RESTART for node_id=%s: soil reset to baseline values",
                        cfg.node_id,
                    )

                else:
                    logging.warning("Unknown event type in queue: %r", evt)

            # Advance soil state (even if sensor fails, soil still evolves slowly)
            soil.step(cfg.publish_interval, cfg.sensor_ranges, timestamp)

            # Advance battery state in sync with publish interval
            if battery_state is not None:
                battery_state.step(cfg.publish_interval)

            missing = random.random() < cfg.failure_rate
            if missing:
                payload_dict = build_failure_payload(cfg, timestamp, rssi, soil, battery_state)
            else:
                payload_dict = build_success_payload(cfg, timestamp, rssi, soil, battery_state)

            payload_json = json.dumps(payload_dict, separators=(",", ":"))
            logging.debug("Payload for %s: %s", cfg.node_id, payload_json)

            mqtt_client.publish(cfg.sensor_data_topic, payload_json)

            # Drive MQTT network once per cycle to process acks and events
            mqtt_client.loop(timeout=0.5)

            time.sleep(cfg.publish_interval)
    except KeyboardInterrupt:
        logging.info("Simulator interrupted, shutting down")
    finally:
        mqtt_client.stop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Farmer Assistant 7-in-1 sensor node simulator."
    )
    parser.add_argument(
        "--mac",
        help=(
            "MAC address for simulated node, in 12-hex format (3C6105761530) "
            "or colon-separated (3C:61:05:76:15:30). If not given, random MAC is used."
        ),
    )
    parser.add_argument(
        "--node-id",
        help=(
            "Node ID string (12 hex chars) used by firmware as MAC. "
            "If --mac is given, this is ignored. If neither is given, random MAC is used."
        ),
    )
    parser.add_argument(
        "--mqtt-uri",
        default="mqtt://localhost:1883",
        help="MQTT broker URI (mqtt://, mqtts://, ws://, wss://, tcp://, ssl://)",
    )
    parser.add_argument(
        "--mqtt-username",
        default=None,
        help="MQTT username (optional)",
    )
    parser.add_argument(
        "--mqtt-password",
        default=None,
        help="MQTT password (optional)",
    )
    parser.add_argument(
        "--sensor-data-topic",
        default="/sensors/data",
        help="MQTT topic for sensor data (default: /sensors/data)",
    )
    parser.add_argument(
        "--event-topic-prefix",
        default="/events",
        help=(
            "MQTT topic prefix for events/commands. "
            "Full topic will be {prefix}/{node_id}. Set empty to disable."
        ),
    )
    parser.add_argument(
        "--autonomous",
        action="store_true",
        help="Set autonomous=True in features",
    )
    parser.add_argument(
        "--has-gps",
        action="store_true",
        help="Include fixed GPS coordinates in JSON payload",
    )
    parser.add_argument(
        "--has-battery-meter",
        action="store_true",
        help="Include battery_voltage in JSON payload",
    )
    parser.add_argument(
        "--has-internal-temp",
        action="store_true",
        help="Include internal_temp in JSON payload",
    )
    parser.add_argument(
        "--accept-external-commands",
        action="store_true",
        help="Subscribe to events topic and process commands (watering, fertilization, relays, restart)",
    )
    parser.add_argument(
        "--has-relay",
        action="store_true",
        help="Simulated node has relays controlled via commands",
    )
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=30.0,
        help="Publish interval in seconds (default: 30.0)",
    )
    parser.add_argument(
        "--failure-rate",
        type=float,
        default=0.0,
        help="Probability [0..1] of emitting a sensor_failure frame instead of data",
    )
    parser.add_argument(
        "--rssi-min",
        type=int,
        default=-85,
        help="Minimum RSSI in dBm (default: -85)",
    )
    parser.add_argument(
        "--rssi-max",
        type=int,
        default=-55,
        help="Maximum RSSI in dBm (default: -55)",
    )
    parser.add_argument(
        "--tls",
        action="store_true",
        help="Use TLS (mqtts://, ssl://, or wss://). Note: scheme in --mqtt-uri should match.",
    )
    parser.add_argument(
        "--insecure-tls",
        action="store_true",
        help="Disable TLS certificate verification (NOT recommended in production).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--gps-lat",
        type=float,
        default=0.0,
        help="Fixed GPS latitude if --has-gps is set",
    )
    parser.add_argument(
        "--gps-lon",
        type=float,
        default=0.0,
        help="Fixed GPS longitude if --has-gps is set",
    )
    parser.add_argument(
        "--gps-alt",
        type=float,
        default=0.0,
        help="Fixed GPS altitude if --has-gps is set",
    )
    parser.add_argument(
        "--last-will-topic",
        default=None,
        help="MQTT Last Will topic (optional)",
    )
    parser.add_argument(
        "--last-will-message",
        default=None,
        help="MQTT Last Will message (optional)",
    )

    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> SimulatorConfig:
    # Determine MAC/node_id
    if args.mac:
        mac_int = parse_mac(args.mac)
        node_id = f"{mac_int:012X}"
    elif args.node_id:
        if not re.fullmatch(r"[0-9A-Fa-f]{12}", args.node_id):
            raise ValueError("--node-id must be 12 hex characters")
        node_id = args.node_id.upper()
        mac_int = int(node_id, 16)
    else:
        mac_int = generate_random_mac()
        node_id = f"{mac_int:012X}"

    features = FeaturesConfig(
        autonomous=args.autonomous,
        has_gps=args.has_gps,
        has_battery_meter=args.has_battery_meter,
        accept_external_commands=args.accept_external_commands,
        has_relay=args.has_relay,
    )

    gps = GPSConfig(
        is_valid=args.has_gps,
        latitude=args.gps_lat,
        longitude=args.gps_lon,
        altitude=args.gps_alt,
    )

    sensor_ranges = SensorRanges()

    cfg = SimulatorConfig(
        node_id=node_id,
        mac_int=mac_int,
        mqtt_uri=args.mqtt_uri,
        mqtt_username=args.mqtt_username,
        mqtt_password=args.mqtt_password,
        sensor_data_topic=args.sensor_data_topic,
        event_topic_prefix=(args.event_topic_prefix or None),
        features=features,
        gps=gps,
        sensor_ranges=sensor_ranges,
        publish_interval=args.publish_interval,
        failure_rate=args.failure_rate,
        rssi_range=(args.rssi_min, args.rssi_max),
        use_tls=args.tls,
        insecure_tls=args.insecure_tls,
        keepalive=60,
        last_will_topic=args.last_will_topic,
        last_will_message=args.last_will_message,
        has_internal_temp=args.has_internal_temp,
    )
    cfg.validate()
    return cfg


def configure_logging(level: str) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    args = parse_args(argv)
    configure_logging(args.log_level)

    try:
        cfg = build_config_from_args(args)
    except Exception as e:
        logging.error("Configuration error: %s", e)
        print(f"ERROR: configuration error: {e}", file=sys.stderr)
        return 1

    logging.info(
        "Starting sensor simulator with node_id=%s, MAC=%s, MQTT=%s",
        cfg.node_id,
        mac_to_colon(cfg.mac_int),
        cfg.mqtt_uri,
    )

    try:
        run_simulator(cfg)
        return 0
    except MQTTConnectError as e:
        # Fatal MQTT connect failure: clear human-readable message only.
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # Don't print traceback on Ctrl+C, just exit cleanly
        return 0
    except Exception as e:
        # For other crashers, print a simple error message instead of huge traceback
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
