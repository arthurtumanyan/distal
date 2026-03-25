#!/usr/bin/env python3
"""
grid-generator.py

Generate sensor coordinates in a grid or a line topology based on a
starting GPS coordinate and spacing in meters, OR load coordinates
from a CSV and render them on a map.

Features:
  - Grid or line topology generation.
  - Corner orientation for grids:
      * --left-bottom  (south-west)
      * --left-top / --left-above  (north-west)
      * --right-bottom (south-east)
      * --right-top / --right-above (north-east)
  - Spacing control:
      * --spacing-m S          : base spacing in meters.
      * --row-spacing-m SR     : row spacing (north-south), overrides --spacing-m for rows.
      * --col-spacing-m SC     : column spacing (east-west), overrides --spacing-m for columns.
  - Optional rotation:
      * --rotation-deg A  -> rotate pattern A degrees clockwise around start point.
        A = 0 => aligned with N/S/E/W.
  - HTML map output:
      * --map-provider leaflet (default, OpenStreetMap)
      * --map-provider google  (Google Maps, SATELLITE)
      * --google-maps-api-key KEY  (required for google)
      * --map-html-out file.html
  - CSV input mode:
      * --input-csv file.csv : load points from CSV instead of generating.
        CSV must contain 'lat' and 'lon' columns; optional 'index','row','col'.

Examples (generation mode):

  # 5x5 grid, start is bottom-left corner, 10 m both directions:
  python3 grid-generator.py \
      --lat 40.386420 --lon 44.413262 \
      --left-bottom \
      --spacing-m 10 \
      --rows 5 --cols 5 \
      --map-html-out orchard_leaflet.html

  # 5x5 grid, 10 m between rows, 8 m between columns, rotated 25°:
  python3 grid-generator.py \
      --lat 40.386420 --lon 44.413262 \
      --left-bottom \
      --row-spacing-m 10 \
      --col-spacing-m 8 \
      --rows 5 --cols 5 \
      --rotation-deg 25 \
      --map-provider google \
      --google-maps-api-key YOUR_REAL_API_KEY \
      --map-html-out orchard_google_rotated.html

  # Line of 10 sensors, base direction north, spacing 7 m, rotated 30°:
  python3 grid-generator.py \
      --lat 40.386420 --lon 44.413262 \
      --spacing-m 7 \
      --topology line \
      --count 10 \
      --direction north \
      --rotation-deg 30 \
      --map-html-out line_rotated.html

Examples (CSV input mode):

  # Render markers from an existing CSV (e.g. sparse_grid.csv) on a Google satellite map:
  python3 grid-generator.py \
      --input-csv sparse_grid.csv \
      --map-provider google \
      --google-maps-api-key YOUR_REAL_API_KEY \
      --map-html-out sparse_grid_map.html

  # Just dump the CSV points back out as text (for sanity check):
  python3 grid-generator.py \
      --input-csv sparse_grid.csv \
      --output-format text
"""

import argparse
import csv
import json
import math
import sys


EARTH_RADIUS_M = 6378137.0  # WGS84 radius in meters


def meters_to_lat_deg(distance_m: float) -> float:
    """Convert a north/south distance in meters to degrees of latitude."""
    return (distance_m / EARTH_RADIUS_M) * (180.0 / math.pi)


def meters_to_lon_deg(distance_m: float, latitude_deg: float) -> float:
    """Convert an east/west distance in meters to degrees of longitude at given latitude."""
    lat_rad = math.radians(latitude_deg)
    return (distance_m / (EARTH_RADIUS_M * math.cos(lat_rad))) * (180.0 / math.pi)


def rotate_offsets(ne_m: float, nn_m: float, rotation_deg: float) -> tuple[float, float]:
    """
    Rotate local offsets (east, north) by rotation_deg degrees clockwise
    around the origin.

    rotation_deg:
      0   -> no rotation (aligned with N/E)
      >0  -> rotate clockwise when viewed on the map.
    """
    if rotation_deg == 0.0:
        return ne_m, nn_m

    angle_rad = math.radians(rotation_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    # x = east, y = north
    x = ne_m
    y = nn_m

    # Clockwise rotation by angle_rad:
    # x' = x*cos(a) + y*sin(a)
    # y' = -x*sin(a) + y*cos(a)
    x_rot = x * cos_a + y * sin_a
    y_rot = -x * sin_a + y * cos_a

    return x_rot, y_rot


def generate_grid(
    start_lat: float,
    start_lon: float,
    row_spacing_m: float,
    col_spacing_m: float,
    rows: int,
    cols: int,
    orientation: str,
    rotation_deg: float,
) -> list[dict]:
    """
    Generate a grid of coordinates.

    orientation:
      - "left-bottom":  start_lat,start_lon is bottom-left  (south-west)  corner.
      - "left-top":     start_lat,start_lon is top-left     (north-west)  corner.
      - "right-bottom": start_lat,start_lon is bottom-right (south-east)  corner.
      - "right-top":    start_lat,start_lon is top-right    (north-east)  corner.

    row_spacing_m: distance between rows along the north-south axis.
    col_spacing_m: distance between columns along the east-west axis.

    rotation_deg:
      - Clockwise rotation of the entire grid (in meters) around the starting point.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive integers")

    if row_spacing_m <= 0.0:
        raise ValueError("row_spacing_m must be positive")
    if col_spacing_m <= 0.0:
        raise ValueError("col_spacing_m must be positive")

    points: list[dict] = []

    for r in range(rows):
        for c in range(cols):
            # Base (unrotated) local offsets in meters: (east, north)
            if orientation == "left-bottom":
                # rows go north, cols go east
                dn_base = float(r) * row_spacing_m
                de_base = float(c) * col_spacing_m
            elif orientation == "left-top":
                # rows go south, cols go east
                dn_base = -float(r) * row_spacing_m
                de_base = float(c) * col_spacing_m
            elif orientation == "right-bottom":
                # rows go north, cols go west
                dn_base = float(r) * row_spacing_m
                de_base = -float(c) * col_spacing_m
            elif orientation == "right-top":
                # rows go south, cols go west
                dn_base = -float(r) * row_spacing_m
                de_base = -float(c) * col_spacing_m
            else:
                raise ValueError(f"Unknown orientation: {orientation}")

            # Apply rotation (clockwise)
            de_rot, dn_rot = rotate_offsets(de_base, dn_base, rotation_deg)

            # Convert local meters to lat/lon (approx, good for small orchards)
            lat = start_lat + meters_to_lat_deg(dn_rot)
            lon = start_lon + meters_to_lon_deg(de_rot, start_lat)

            points.append(
                {
                    "index": len(points) + 1,
                    "row": r + 1,
                    "col": c + 1,
                    "lat": lat,
                    "lon": lon,
                }
            )

    return points


def generate_line(
    start_lat: float,
    start_lon: float,
    spacing_m: float,
    count: int,
    direction: str,
    rotation_deg: float,
) -> list[dict]:
    """
    Generate a line of coordinates.

    direction: "north", "south", "east", or "west" (base direction before rotation)
    rotation_deg: clockwise rotation of the line around the starting point.
        Example:
          direction="north", rotation_deg=30 -> line at bearing 30° from north.
    """
    if count <= 0:
        raise ValueError("count must be a positive integer")
    if spacing_m <= 0.0:
        raise ValueError("spacing_m must be positive for line topology")

    points: list[dict] = []

    for i in range(count):
        step = float(i) * spacing_m

        # Base offsets (before rotation), in meters
        if direction == "north":
            dn_base = step
            de_base = 0.0
        elif direction == "south":
            dn_base = -step
            de_base = 0.0
        elif direction == "east":
            dn_base = 0.0
            de_base = step
        elif direction == "west":
            dn_base = 0.0
            de_base = -step
        else:
            raise ValueError(f"Unknown direction: {direction}")

        # Apply rotation (clockwise)
        de_rot, dn_rot = rotate_offsets(de_base, dn_base, rotation_deg)

        lat = start_lat + meters_to_lat_deg(dn_rot)
        lon = start_lon + meters_to_lon_deg(de_rot, start_lat)

        points.append(
            {
                "index": i + 1,
                "row": None,
                "col": None,
                "lat": lat,
                "lon": lon,
            }
        )

    return points


def print_points(points: list[dict], output_format: str, topology: str) -> None:
    if output_format == "csv":
        if topology == "grid":
            print("index,row,col,lat,lon")
            for p in points:
                print(
                    f"{p['index']},{p['row']},{p['col']},"
                    f"{p['lat']:.8f},{p['lon']:.8f}"
                )
        else:
            print("index,lat,lon")
            for p in points:
                print(f"{p['index']},{p['lat']:.8f},{p['lon']:.8f}")
    else:
        if topology == "grid":
            print("Grid coordinates:")
            for p in points:
                print(
                    f"{p['index']:3d}  row={p['row']:2d}  col={p['col']:2d}  "
                    f"lat={p['lat']:.8f}  lon={p['lon']:.8f}"
                )
        else:
            print("Line coordinates:")
            for p in points:
                print(
                    f"{p['index']:3d}  lat={p['lat']:.8f}  lon={p['lon']:.8f}"
                )


def auto_rows_cols_from_count(count: int) -> tuple[int, int]:
    """
    Given a sensor count, choose rows and cols that form a nearly square grid.
    """
    if count <= 0:
        raise ValueError("count must be positive for auto grid sizing")

    cols = int(math.sqrt(count))
    if cols < 1:
        cols = 1
    rows = count // cols
    if rows * cols < count:
        rows += 1
    return rows, cols


def load_points_from_csv(path: str) -> list[dict]:
    """
    Load points from a CSV file.

    Required columns (case-insensitive):
      - lat
      - lon

    Optional columns:
      - index
      - row
      - col

    Returns a list of dicts:
      { "index": int, "row": int|None, "col": int|None, "lat": float, "lon": float }
    """
    points: list[dict] = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header row")

        # Map lowercase fieldname -> original
        field_map: dict[str, str] = {name.lower(): name for name in reader.fieldnames}

        def get_field(name: str) -> str | None:
            return field_map.get(name)

        lat_key = get_field("lat")
        lon_key = get_field("lon")
        if lat_key is None or lon_key is None:
            raise ValueError("CSV must contain 'lat' and 'lon' columns")

        index_key = get_field("index")
        row_key = get_field("row")
        col_key = get_field("col")

        idx_counter = 1

        for raw in reader:
            try:
                lat = float(raw[lat_key])
                lon = float(raw[lon_key])
            except (KeyError, TypeError, ValueError):
                # skip malformed lines
                continue

            if index_key is not None and raw.get(index_key):
                try:
                    index = int(raw[index_key])
                except ValueError:
                    index = idx_counter
            else:
                index = idx_counter
            idx_counter += 1

            row_val: int | None
            col_val: int | None

            if row_key is not None and raw.get(row_key):
                try:
                    row_val = int(raw[row_key])
                except ValueError:
                    row_val = None
            else:
                row_val = None

            if col_key is not None and raw.get(col_key):
                try:
                    col_val = int(raw[col_key])
                except ValueError:
                    col_val = None
            else:
                col_val = None

            points.append(
                {
                    "index": index,
                    "row": row_val,
                    "col": col_val,
                    "lat": lat,
                    "lon": lon,
                }
            )

    if not points:
        raise ValueError("No valid points found in CSV")

    return points


def generate_leaflet_html_map(points: list[dict], output_path: str) -> None:
    """
    Generate an HTML file with a Leaflet + OpenStreetMap map and sensor markers.
    """
    if not points:
        raise ValueError("No points to plot on the map")

    avg_lat = sum(p["lat"] for p in points) / len(points)
    avg_lon = sum(p["lon"] for p in points) / len(points)

    sensors_js = [
        {
            "index": p["index"],
            "lat": p["lat"],
            "lon": p["lon"],
            "row": p["row"],
            "col": p["col"],
        }
        for p in points
    ]
    sensors_json = json.dumps(sensors_js, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Sensor Map (Leaflet)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <!-- Leaflet CSS -->
  <link
    rel="stylesheet"
    href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
    crossorigin=""
  />
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      height: 100%;
    }}
    #map {{
      width: 100%;
      height: 100%;
    }}
  </style>
</head>
<body>
  <div id="map"></div>

  <!-- Leaflet JS -->
  <script
    src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
    integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="
    crossorigin=""
  ></script>

  <script>
    var map = L.map('map').setView([{avg_lat:.8f}, {avg_lon:.8f}], 18);

    L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      maxZoom: 22,
      attribution: '&copy; OpenStreetMap contributors'
    }}).addTo(map);

    var sensors = {sensors_json};

    sensors.forEach(function(s) {{
      var label = "Sensor " + s.index;
      if (s.row !== null && s.col !== null) {{
        label += " (row " + s.row + ", col " + s.col + ")";
      }}
      L.marker([s.lat, s.lon]).addTo(map)
        .bindPopup(label + "<br>Lat: " + s.lat.toFixed(8) +
                   "<br>Lon: " + s.lon.toFixed(8));
    }});
  </script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def generate_google_html_map(points: list[dict], output_path: str, api_key: str) -> None:
    """
    Generate an HTML file with a Google Maps (SATELLITE) map and sensor markers.
    """
    if not points:
        raise ValueError("No points to plot on the map")
    if not api_key:
        raise ValueError("Google Maps API key is required for Google map output")

    avg_lat = sum(p["lat"] for p in points) / len(points)
    avg_lon = sum(p["lon"] for p in points) / len(points)

    sensors_js = [
        {
            "index": p["index"],
            "lat": p["lat"],
            "lon": p["lon"],
            "row": p["row"],
            "col": p["col"],
        }
        for p in points
    ]
    sensors_json = json.dumps(sensors_js, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Sensor Map (Google Maps - Satellite)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      height: 100%;
    }}
    #map {{
      width: 100%;
      height: 100%;
    }}
  </style>
</head>
<body>
  <div id="map"></div>

  <script>
    var sensors = {sensors_json};

    function initMap() {{
      var center = {{ lat: {avg_lat:.8f}, lng: {avg_lon:.8f} }};
      var map = new google.maps.Map(document.getElementById('map'), {{
        zoom: 19,
        center: center,
        mapTypeId: google.maps.MapTypeId.SATELLITE
      }});

      sensors.forEach(function(s) {{
        var pos = {{ lat: s.lat, lng: s.lon }};
        var label = "Sensor " + s.index;
        if (s.row !== null && s.col !== null) {{
          label += " (row " + s.row + ", col " + s.col + ")";
        }}

        var marker = new google.maps.Marker({{
          position: pos,
          map: map,
          title: label
        }});

        var infowindow = new google.maps.InfoWindow({{
          content: label + "<br>Lat: " + s.lat.toFixed(8) +
                   "<br>Lon: " + s.lon.toFixed(8)
        }});

        marker.addListener('click', function() {{
          infowindow.open(map, marker);
        }});
      }});
    }}
  </script>

  <script async defer
    src="https://maps.googleapis.com/maps/api/js?key={api_key}&callback=initMap">
  </script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate sensor coordinates in a grid or line topology, "
            "or load them from a CSV, and optionally render a map."
        )
    )

    # CSV input mode (skips generation if provided)
    parser.add_argument(
        "--input-csv",
        help=(
            "Load points from CSV instead of generating. "
            "CSV must have 'lat' and 'lon' columns; optional 'index','row','col'."
        ),
    )

    # Starting coordinate (required only in generation mode)
    parser.add_argument(
        "--lat",
        type=float,
        help="Starting latitude in decimal degrees (generation mode).",
    )
    parser.add_argument(
        "--lon",
        type=float,
        help="Starting longitude in decimal degrees (generation mode).",
    )

    # Base spacing, and per-row / per-column overrides
    parser.add_argument(
        "--spacing-m",
        type=float,
        help=(
            "Base spacing between sensors in meters. "
            "Used for both rows and columns if --row-spacing-m / --col-spacing-m "
            "are not specified (generation mode)."
        ),
    )
    parser.add_argument(
        "--row-spacing-m",
        type=float,
        help="Row spacing (north-south) in meters; overrides --spacing-m for rows.",
    )
    parser.add_argument(
        "--col-spacing-m",
        type=float,
        help="Column spacing (east-west) in meters; overrides --spacing-m for columns.",
    )

    # Orientation (corner) selection for grids
    orientation_group = parser.add_mutually_exclusive_group()
    orientation_group.add_argument(
        "--left-bottom",
        dest="orientation",
        action="store_const",
        const="left-bottom",
        help="Start coordinate is bottom-left (south-west) grid corner.",
    )
    orientation_group.add_argument(
        "--left-above",
        dest="orientation",
        action="store_const",
        const="left-top",
        help="Alias for --left-top: start coordinate is top-left (north-west) grid corner.",
    )
    orientation_group.add_argument(
        "--left-top",
        dest="orientation",
        action="store_const",
        const="left-top",
        help="Start coordinate is top-left (north-west) grid corner.",
    )
    orientation_group.add_argument(
        "--right-bottom",
        dest="orientation",
        action="store_const",
        const="right-bottom",
        help="Start coordinate is bottom-right (south-east) grid corner.",
    )
    orientation_group.add_argument(
        "--right-above",
        dest="orientation",
        action="store_const",
        const="right-top",
        help="Alias for --right-top: start coordinate is top-right (north-east) grid corner.",
    )
    orientation_group.add_argument(
        "--right-top",
        dest="orientation",
        action="store_const",
        const="right-top",
        help="Start coordinate is top-right (north-east) grid corner.",
    )

    parser.add_argument(
        "--rows",
        type=int,
        help="Number of rows for grid topology (generation mode).",
    )
    parser.add_argument(
        "--cols",
        type=int,
        help="Number of columns for grid topology (generation mode).",
    )

    parser.add_argument(
        "--count",
        type=int,
        help="Total number of sensors (used for line topology or auto grid sizing).",
    )

    parser.add_argument(
        "--topology",
        choices=["grid", "line"],
        default="grid",
        help="Topology for generation: 'grid' or 'line'. Default is 'grid'.",
    )

    parser.add_argument(
        "--direction",
        choices=["north", "south", "east", "west"],
        default="north",
        help="Base direction for line topology (generation mode). Default is 'north'.",
    )

    parser.add_argument(
        "--rotation-deg",
        type=float,
        default=0.0,
        help=(
            "Clockwise rotation in degrees applied to the entire grid/line around the "
            "starting point (generation mode). 0 = aligned with N/S and E/W."
        ),
    )

    parser.add_argument(
        "--output-format",
        choices=["text", "csv"],
        default="text",
        help="Output format for coordinates: 'text' or 'csv'. Default is 'text'.",
    )

    parser.add_argument(
        "--map-html-out",
        metavar="FILE",
        help="Optional: write an HTML map with sensor markers to FILE.",
    )

    parser.add_argument(
        "--map-provider",
        choices=["leaflet", "google"],
        default="leaflet",
        help="Map provider for HTML output. Default is 'leaflet' (OpenStreetMap).",
    )

    parser.add_argument(
        "--google-maps-api-key",
        help="Google Maps JavaScript API key (required if --map-provider google).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # If CSV input is provided, skip generation and just load points
    if args.input_csv:
        try:
            points = load_points_from_csv(args.input_csv)
        except ValueError as e:
            print(f"Error loading CSV: {e}", file=sys.stderr)
            sys.exit(1)

        # Decide topology label for printing: grid if we have row+col, else line
        has_grid_info = any(
            p["row"] is not None and p["col"] is not None for p in points
        )
        topology_used = "grid" if has_grid_info else "line"

    else:
        # Generation mode: validate required parameters
        if args.lat is None or args.lon is None:
            print(
                "Error: --lat and --lon are required in generation mode "
                "(when --input-csv is not used).",
                file=sys.stderr,
            )
            sys.exit(1)

        spacing_m = args.spacing_m
        row_spacing_m = args.row_spacing_m
        col_spacing_m = args.col_spacing_m

        # Validate raw spacing inputs if provided
        for name, value in (
            ("--spacing-m", spacing_m),
            ("--row-spacing-m", row_spacing_m),
            ("--col-spacing-m", col_spacing_m),
        ):
            if value is not None and value <= 0.0:
                print(f"Error: {name} must be positive.", file=sys.stderr)
                sys.exit(1)

        # At least one spacing must be provided
        if spacing_m is None and row_spacing_m is None and col_spacing_m is None:
            print(
                "Error: specify at least one of --spacing-m, --row-spacing-m, "
                "or --col-spacing-m in generation mode.",
                file=sys.stderr,
            )
            sys.exit(1)

        # Derive effective row/col spacing for grid topology
        if row_spacing_m is None and spacing_m is not None:
            row_spacing_m = spacing_m
        if col_spacing_m is None and spacing_m is not None:
            col_spacing_m = spacing_m

        # Default orientation if nothing is specified (for grids)
        if args.orientation is None:
            orientation = "left-bottom"
        else:
            orientation = args.orientation

        try:
            if args.topology == "grid":
                rows = args.rows
                cols = args.cols

                # Auto size from count if only count is given
                if rows is None and cols is None and args.count is not None:
                    rows, cols = auto_rows_cols_from_count(args.count)
                elif rows is not None and cols is None:
                    cols = rows
                elif cols is not None and rows is None:
                    rows = cols

                if rows is None or cols is None:
                    print(
                        "Error: for grid topology, specify --rows and --cols, "
                        "or a single --rows (for square), or --count.",
                        file=sys.stderr,
                    )
                    sys.exit(1)

                if row_spacing_m is None or col_spacing_m is None:
                    print(
                        "Error: effective row and column spacing could not be "
                        "determined. Provide --spacing-m or both "
                        "--row-spacing-m and --col-spacing-m.",
                        file=sys.stderr,
                    )
                    sys.exit(1)

                points = generate_grid(
                    start_lat=args.lat,
                    start_lon=args.lon,
                    row_spacing_m=row_spacing_m,
                    col_spacing_m=col_spacing_m,
                    rows=rows,
                    cols=cols,
                    orientation=orientation,
                    rotation_deg=args.rotation_deg,
                )

            elif args.topology == "line":
                if args.count is None:
                    print(
                        "Error: for line topology, you must specify --count.",
                        file=sys.stderr,
                    )
                    sys.exit(1)

                # Determine step spacing for line
                if spacing_m is not None:
                    step_spacing = spacing_m
                elif row_spacing_m is not None:
                    step_spacing = row_spacing_m
                elif col_spacing_m is not None:
                    step_spacing = col_spacing_m
                else:
                    print(
                        "Error: no spacing available for line topology. "
                        "Provide --spacing-m or one of "
                        "--row-spacing-m / --col-spacing-m.",
                        file=sys.stderr,
                    )
                    sys.exit(1)

                points = generate_line(
                    start_lat=args.lat,
                    start_lon=args.lon,
                    spacing_m=step_spacing,
                    count=args.count,
                    direction=args.direction,
                    rotation_deg=args.rotation_deg,
                )
            else:
                print(
                    f"Error: unsupported topology '{args.topology}'.",
                    file=sys.stderr,
                )
                sys.exit(1)

        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

        topology_used = args.topology

    # Print coordinates to stdout
    print_points(points, args.output_format, topology_used)

    # Optionally generate HTML map
    if args.map_html_out:
        try:
            if args.map_provider == "leaflet":
                generate_leaflet_html_map(points, args.map_html_out)
            else:
                if not args.google_maps_api_key:
                    print(
                        "Error: --google-maps-api-key is required when "
                        "--map-provider google is used.",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                generate_google_html_map(
                    points,
                    args.map_html_out,
                    args.google_maps_api_key,
                )
            print(f"\nHTML map written to: {args.map_html_out}")
        except Exception as e:
            print(f"Error generating HTML map: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
