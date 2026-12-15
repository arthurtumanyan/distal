# distal

Code for the Farmer Assistant smart-agriculture IoT work: an emulator of the
AgroClient soil-sensor node, tools for laying out sensors in a field, a
reachability (outage) analysis of a real deployment, and a digital-twin
evaluation of a rule-based irrigation/rainfall event classifier.

Everything lives in `fa-virtual-agents/`:

| File | Purpose |
|------|---------|
| `sensor-agent.py` | Emulates one AgroClient node: 7-in-1 soil readings, battery, GPS, sensor-failure frames; publishes JSON over MQTT and accepts watering, fertilization, relay and restart commands. |
| `run_agents.py` | Starts, stops or manages N `sensor-agent` containers on a coordinate grid. |
| `Dockerfile`, `Dockerfile.runner` | Images for the agent and for `run_agents.py`. |
| `docker-compose.yaml` | One agent. |
| `docker-compose-50.yaml` | 50 agents with fixed MACs and positions. |
| `docker-compose.runner.yml` | `run_agents.py` in manager mode (starts agents on `up`, removes them on `down`). |
| `grid-generator.py` | Grid or line sensor layouts from a start coordinate; CSV/text output and Leaflet or Google Maps HTML. |
| `filter_sparse_grid.py` | Keeps every 3rd row and 2nd column of a generated grid. |
| `analyze_outages.py` | Detects gaps in InfluxDB exports and computes uptime. |
| `visualize_outages.py`, `visualize_timeline.py`, `visualize_timeline_separate.py` | Plots of the outages found by `analyze_outages.py`. |
| `twin_eval.py` | Twin ensemble evaluation of the event classifier. |
| `twin_eval_results.json`, `twin_ground_truth.json`, `twin_classifier_events.json` | Results of the published run of `twin_eval.py`. |
| `uptime_summary.txt` | Results of the published run of `analyze_outages.py`. |

## Requirements

Python 3.10 or newer.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

`grid-generator.py` and `filter_sparse_grid.py` need only the standard
library; `sensor-agent.py` needs `paho-mqtt`; the analysis scripts need
pandas, numpy and matplotlib. Running the agents in containers needs Docker
with the Compose plugin, and an MQTT broker such as Mosquitto.

## 1. Sensor-node emulator

Start a broker and one node, and watch its frames:

```sh
mosquitto -p 1883 &
mosquitto_sub -t /sensors/data -v &
python3 fa-virtual-agents/sensor-agent.py \
    --mqtt-uri mqtt://127.0.0.1:1883 \
    --mac 02:FA:00:00:00:01 \
    --has-gps --gps-lat 40.18 --gps-lon 44.51 --gps-alt 1050 \
    --has-battery-meter --has-relay --accept-external-commands \
    --publish-interval 30 --failure-rate 0.05
```

Commands go to `<event-topic-prefix>/<node_id>` (the prefix defaults to
`/events`; the compose files use `/sensors/events`). The node reads them once
per publish interval.

```sh
mosquitto_pub -q 1 -t /events/02FA00000001 -m '{"type":"watering","amount":1.0}'
mosquitto_pub -q 1 -t /events/02FA00000001 -m '{"type":"fertilization","n":150,"p":80,"k":120}'
mosquitto_pub -q 1 -t /events/02FA00000001 -m 'OPEN_RELAY-1'
mosquitto_pub -q 1 -t /events/02FA00000001 -m 'RESTART'
```

`python3 fa-virtual-agents/sensor-agent.py --help` lists every option.

### Many nodes in containers

The compose files point the agents at `mqtt://10.20.30.2:1883`; change
`--mqtt-uri` to your broker first. All containers use host networking.

```sh
cd fa-virtual-agents

# 50 nodes at fixed positions
docker compose -f docker-compose-50.yaml up -d
docker compose -f docker-compose-50.yaml down

# N nodes on a grid, managed by run_agents.py (count, spacing and base
# point are set in the file)
docker compose -f docker-compose.runner.yml up -d --build
docker compose -f docker-compose.runner.yml down
```

`run_agents.py` can also be run directly on a host with the Docker CLI. Build
the agent image first with `docker build -t fa-sensor-agent:latest .`, then
run `python3 run_agents.py --mode start --count 10 --mqtt-uri mqtt://127.0.0.1:1883`
and later `python3 run_agents.py --mode stop --count 10`.

## 2. Sensor layout

```sh
cd fa-virtual-agents
python3 grid-generator.py --lat 40.18 --lon 44.51 --left-bottom \
    --spacing-m 10 --rows 12 --cols 10 --output-format csv > grid.csv
python3 filter_sparse_grid.py grid.csv > sparse_grid.csv
python3 grid-generator.py --input-csv sparse_grid.csv --map-html-out sparse_grid.html
```

`python3 grid-generator.py --help` covers rotation, row/column spacing, line
topology and Google Maps output.

## 3. Outage analysis

Inputs, in the directory you run from: two InfluxDB annotated-CSV exports
(three annotation lines, then a header with a `_time` column).

| File | Contents |
|------|----------|
| `query_meteo_full.csv` | Weather-station series. A gap longer than 1.5 min counts as an outage. |
| `query_soil_data.csv` | Soil-sensor series. A gap longer than 2.5 min counts as an outage. |

```sh
python3 /path/to/fa-virtual-agents/analyze_outages.py
python3 /path/to/fa-virtual-agents/visualize_outages.py
python3 /path/to/fa-virtual-agents/visualize_timeline.py
python3 /path/to/fa-virtual-agents/visualize_timeline_separate.py
```

`analyze_outages.py` writes `meteo_outages.csv`, `soil_outages.csv` and
`uptime_summary.txt`. The plotting scripts read the two outage files (the
timeline scripts also read the exports) and write `outage_timeline.png`,
`timeline_visualization.png`, `timeline_meteo.png` and `timeline_soil.png`.
The uptime figures and outage counts written on `outage_timeline.png` are
those of the published run.

## 4. Twin evaluation of the event classifier

Inputs:

| File | Columns |
|------|---------|
| soil dataset | `timestamp`, `moisture` (%), any other numeric columns |
| meteo dataset | `timestamp`, `rain_mm` (cumulative rain gauge), any other numeric columns |

Timestamps without a time zone are taken as UTC. Only the period covered by
both files is used.

```sh
python3 fa-virtual-agents/twin_eval.py \
    --soil final_dataset_soil.csv \
    --meteo final_dataset_meteo.csv \
    --out-dir results/
```

Without options the script reads `fa-virtual-agents/final_dataset_soil.csv`
and `final_dataset_meteo.csv` in the repository root, and writes next to
itself. It writes:

- `twin_eval_results.json`: precision, recall, F1 and uncertain rate per class;
- `twin_ground_truth.json`: the 50 injected irrigation and 50 injected rainfall events;
- `twin_classifier_events.json`: every event the classifier reported.

The run is deterministic (seed 42). The injected events depend only on the
seed and on the common period, so for the published period
(2025-07-22 12:09 to 2025-10-08 14:58 UTC) `twin_ground_truth.json` is
reproduced exactly; the classifier output depends on the measured data.

## Data

The field datasets read by `analyze_outages.py`, the plotting scripts and
`twin_eval.py` are not included in this repository.
