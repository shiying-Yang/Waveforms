from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNException, FDSNNoDataException
from obspy.geodetics import gps2dist_azimuth


GOSSIP_URL = (
    "https://terremoti.ov.ingv.it/gossip/flegrei/{year}/event_{event_id}.json"
)
FDSN_BASE_URL = "https://webservices.ingv.it"
CHANNEL_PREFIX_PRIORITY = ("HH", "EH", "BH", "SH", "HN", "EN")

MAINSHOCK_PLOT_BEFORE = 2.0
MAINSHOCK_PLOT_AFTER = 25.0

PRE_EVENT_PLOT_BEFORE = 900.0
PRE_EVENT_PLOT_AFTER = 0.0

ONE_HOUR_PLOT_BEFORE = 3600.0
ONE_HOUR_PLOT_AFTER = 25.0

TWENTY_MINUTE_PLOT_BEFORE = 1200.0
TWENTY_MINUTE_PLOT_AFTER = 25.0

DETECTION_WINDOW_BEFORE = 3600.0
DETECTION_WINDOW_AFTER = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download GOSSIP bulletin waveforms, plot vertical traces by "
            "distance, and mark bulletin arrivals."
        )
    )
    parser.add_argument("--event-id", type=int, default=35846)
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument(
        "--event-json",
        default=None,
        help="Complete GOSSIP JSON URL. Overrides event ID and year.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output folder. Default: ./event_<event_id>",
    )
    parser.add_argument("--download-before", type=float, default=3600.0)
    parser.add_argument("--download-after", type=float, default=120.0)
    parser.add_argument(
        "--plot-before",
        type=float,
        default=MAINSHOCK_PLOT_BEFORE,
    )
    parser.add_argument(
        "--plot-after",
        type=float,
        default=MAINSHOCK_PLOT_AFTER,
    )
    parser.add_argument(
        "--pre-event-plot-before",
        type=float,
        default=PRE_EVENT_PLOT_BEFORE,
    )
    parser.add_argument(
        "--pre-event-plot-after",
        type=float,
        default=PRE_EVENT_PLOT_AFTER,
    )
    parser.add_argument(
        "--detection-window-before",
        type=float,
        default=DETECTION_WINDOW_BEFORE,
    )
    parser.add_argument(
        "--detection-window-after",
        type=float,
        default=DETECTION_WINDOW_AFTER,
    )
    parser.add_argument("--filter-low", type=float, default=1.0)
    parser.add_argument("--filter-high", type=float, default=15.0)
    parser.add_argument("--filter-corners", type=int, default=4)
    parser.add_argument(
        "--response-prefilt",
        nargs=4,
        type=float,
        metavar=("F1", "F2", "F3", "F4"),
        default=(0.2, 0.5, 20.0, 25.0),
    )
    parser.add_argument(
        "--keep-counts",
        action="store_true",
        help="Keep counts instead of removing the instrument response.",
    )
    parser.add_argument(
        "--require-three-components",
        action="store_true",
        help="Require Z and two horizontal components.",
    )
    return parser.parse_args()


def download_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "ObsPy-GOSSIP-workflow/2.0"})
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def select_magnitude(event: dict) -> tuple[float, str]:
    magnitudes = event.get("magnitudos", [])
    if not magnitudes:
        raise ValueError("The GOSSIP JSON does not contain a magnitude.")
    selected = max(magnitudes, key=lambda item: float(item["value"]))
    value = float(selected["value"])
    code = str(selected.get("type", "")).strip().upper()
    label = {"D": "Md", "L": "ML", "W": "Mw"}.get(
        code, "M" + code.lower() if code else "M"
    )
    return value, label


def has_three_components(prefix: str, channels: set[str]) -> bool:
    return (
        prefix + "Z" in channels
        and (
            {prefix + "N", prefix + "E"}.issubset(channels)
            or {prefix + "1", prefix + "2"}.issubset(channels)
        )
    )


def choose_channel_families(
    inventory, bulletin_stations: set[str], require_three_components: bool
) -> dict[str, dict]:
    grouped: dict[tuple, set[str]] = defaultdict(set)
    coordinates: dict[tuple, tuple[float, float]] = {}

    for network in inventory:
        for station in network:
            if station.code not in bulletin_stations:
                continue
            for channel in station:
                code = channel.code
                if len(code) != 3 or code[:2] not in CHANNEL_PREFIX_PRIORITY:
                    continue
                key = (
                    network.code,
                    station.code,
                    channel.location_code or "",
                    code[:2],
                )
                grouped[key].add(code)
                coordinates[key] = (
                    float(station.latitude),
                    float(station.longitude),
                )

    choices_by_station: dict[str, list[dict]] = defaultdict(list)
    for key, channels in grouped.items():
        network, station, location, prefix = key
        if prefix + "Z" not in channels:
            continue
        if require_three_components and not has_three_components(prefix, channels):
            continue
        latitude, longitude = coordinates[key]
        choices_by_station[station].append(
            {
                "network": network,
                "station": station,
                "location": location,
                "prefix": prefix,
                "channels": sorted(channels),
                "latitude": latitude,
                "longitude": longitude,
            }
        )

    selected: dict[str, dict] = {}
    for station, choices in choices_by_station.items():
        choices.sort(
            key=lambda item: (
                CHANNEL_PREFIX_PRIORITY.index(item["prefix"]),
                item["network"] != "IV",
                item["location"] != "",
                -len(item["channels"]),
            )
        )
        selected[station] = choices[0]
    return selected


def make_bulk_request(families: dict, starttime, endtime) -> list[tuple]:
    request = []
    for family in families.values():
        for channel in family["channels"]:
            request.append(
                (
                    family["network"],
                    family["station"],
                    family["location"],
                    channel,
                    starttime,
                    endtime,
                )
            )
    return request


def clear_mseed_encoding(stream: Stream) -> None:
    for trace in stream:
        if "mseed" in trace.stats:
            trace.stats.mseed.pop("encoding", None)


def download_waveforms(client, families: dict, starttime, endtime) -> Stream:
    bulk = make_bulk_request(families, starttime, endtime)
    if not bulk:
        return Stream()

    stream = Stream()
    try:
        stream = client.get_waveforms_bulk(bulk)
    except (FDSNNoDataException, FDSNException, OSError) as exc:
        print(f"Bulk request failed; retrying by station: {exc}", file=sys.stderr)

    for family in families.values():
        vertical = family["prefix"] + "Z"
        existing = stream.select(
            network=family["network"],
            station=family["station"],
            location=family["location"],
            channel=vertical,
        )
        if existing:
            continue
        try:
            station_stream = client.get_waveforms(
                network=family["network"],
                station=family["station"],
                location=family["location"],
                channel=family["prefix"] + "?",
                starttime=starttime,
                endtime=endtime,
            )
            stream += station_stream
        except (FDSNNoDataException, FDSNException, OSError) as exc:
            print(
                f"No waveform for {family['station']} "
                f"({family['network']}.{family['location']}.{family['prefix']}?): "
                f"{exc}",
                file=sys.stderr,
            )
    stream.sort()
    return stream


def get_vertical_trace(stream: Stream, family: dict):
    vertical = family["prefix"] + "Z"
    selected = stream.select(
        network=family["network"],
        station=family["station"],
        location=family["location"],
        channel=vertical,
    ).copy()
    if not selected:
        return None
    try:
        selected.merge(method=1, fill_value="interpolate")
    except Exception as exc:
        print(f"Could not merge {family['station']}: {exc}", file=sys.stderr)
    return max(selected, key=lambda tr: tr.stats.npts).copy()


def process_trace(trace, inventory, args) -> tuple[object, bool, str]:
    trace.detrend("demean")
    trace.detrend("linear")
    trace.taper(max_percentage=0.05, type="cosine")

    response_removed = False
    units = "counts"
    if not args.keep_counts:
        try:
            trace.remove_response(
                inventory=inventory,
                output="VEL",
                pre_filt=tuple(args.response_prefilt),
                water_level=60,
                zero_mean=False,
                taper=False,
            )
            response_removed = True
            units = "m/s"
        except Exception as exc:
            print(
                f"Response removal failed for {trace.id}; retaining counts: {exc}",
                file=sys.stderr,
            )

    nyquist = 0.5 * float(trace.stats.sampling_rate)
    highcut = min(args.filter_high, 0.8 * nyquist)
    if highcut <= args.filter_low:
        raise ValueError(
            f"Invalid filter for {trace.id}: low={args.filter_low}, "
            f"usable high={highcut}."
        )
    trace.filter(
        "bandpass",
        freqmin=args.filter_low,
        freqmax=highcut,
        corners=args.filter_corners,
        zerophase=True,
    )
    return trace, response_removed, units


def phase_fields(station_picks: dict, origin: UTCDateTime, phase: str):
    phase_pick = station_picks.get(phase)
    if not phase_pick:
        return "", ""
    pick_time = UTCDateTime(float(phase_pick["epoch"]))
    return pick_time.isoformat(), float(pick_time - origin)


def write_station_table(path: Path, records: list[dict], picks: dict, origin) -> None:
    fields = [
        "station",
        "network",
        "location",
        "channel",
        "epicentral_distance_km",
        "p_utc",
        "p_after_origin_s",
        "s_utc",
        "s_after_origin_s",
        "response_removed",
        "units",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            p_utc, p_relative = phase_fields(picks[record["station"]], origin, "P")
            s_utc, s_relative = phase_fields(picks[record["station"]], origin, "S")
            writer.writerow(
                {
                    "station": record["station"],
                    "network": record["network"],
                    "location": record["location"] or "--",
                    "channel": record["channel"],
                    "epicentral_distance_km": f"{record['distance_km']:.3f}",
                    "p_utc": p_utc,
                    "p_after_origin_s": (
                        f"{p_relative:.3f}" if p_relative != "" else ""
                    ),
                    "s_utc": s_utc,
                    "s_after_origin_s": (
                        f"{s_relative:.3f}" if s_relative != "" else ""
                    ),
                    "response_removed": record["response_removed"],
                    "units": record["units"],
                }
            )


def plot_record_section(
    records: list[dict],
    picks: dict,
    origin,
    event,
    magnitude,
    magnitude_label,
    args,
    output_dir: Path,
    plot_before: float | None = None,
    plot_after: float | None = None,
    output_suffix: str = "distance_section",
) -> None:
    if plot_before is None:
        plot_before = args.plot_before
    if plot_after is None:
        plot_after = args.plot_after

    records.sort(key=lambda item: item["distance_km"])
    fig_height = max(7.0, 0.42 * len(records) + 2.2)
    fig, ax = plt.subplots(figsize=(14, fig_height))

    for row, record in enumerate(records):
        trace = record["trace"].copy()
        trace.trim(
            origin - plot_before,
            origin + plot_after,
            pad=False,
        )
        if trace.stats.npts < 2:
            continue
        x = trace.times(reftime=origin)
        data = np.asarray(trace.data, dtype=float)
        finite = np.isfinite(data)
        if not finite.any():
            continue
        data = np.where(finite, data, 0.0)
        scale = float(np.percentile(np.abs(data[finite]), 99.0))
        if not np.isfinite(scale) or scale == 0:
            scale = float(np.max(np.abs(data))) or 1.0
        ax.plot(x, row + 0.34 * data / scale, color="black", linewidth=0.65)

        for phase, color in (("P", "#d62728"), ("S", "#1f77b4")):
            phase_pick = picks[record["station"]].get(phase)
            if not phase_pick:
                continue
            relative = float(phase_pick["epoch"]) - float(origin)
            if -plot_before <= relative <= plot_after:
                ax.vlines(
                    relative,
                    row - 0.42,
                    row + 0.42,
                    color=color,
                    linewidth=1.5,
                    zorder=3,
                )

    labels = [
        f"{r['network']}.{r['station']}.{r['location'] or '--'}.{r['channel']}"
        f"   {r['distance_km']:.2f} km"
        for r in records
    ]
    ax.set_yticks(range(len(records)), labels=labels)
    ax.set_ylim(-0.8, len(records) - 0.2)
    ax.invert_yaxis()
    ax.set_xlim(-plot_before, plot_after)
    ax.axvline(0, color="0.55", linestyle=":", linewidth=1.0)
    ax.grid(axis="x", color="0.88", linewidth=0.7)
    ax.set_xlabel("Time relative to origin (s)")
    ax.set_ylabel("Station, channel and epicentral distance")

    event_id = event["id"]
    ax.set_title(
        f"Campi Flegrei GOSSIP event {event_id} | "
        f"{magnitude_label} {magnitude:.1f} | {origin.isoformat()}\n"
        f"Vertical components, {args.filter_low:g}-{args.filter_high:g} Hz, "
        "individually normalized"
    )
    ax.legend(
        handles=[
            Line2D([0], [0], color="#d62728", lw=1.8, label="GOSSIP P"),
            Line2D([0], [0], color="#1f77b4", lw=1.8, label="GOSSIP S"),
        ],
        loc="upper right",
    )
    location = event["location"]
    fig.text(
        0.01,
        0.01,
        f"Epicentre: {location['latitude']:.5f}N, "
        f"{location['longitude']:.5f}E; depth {location['depth']:.2f} km. "
        "No S marker = no S pick in the bulletin. "
        "Traces are normalized independently; cross-station amplitudes are "
        "not comparable.",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    stem = output_dir / f"event_{event_id}_{output_suffix}"
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    event_url = args.event_json or GOSSIP_URL.format(
        year=args.year, event_id=args.event_id
    )
    event = download_json(event_url)
    magnitude, magnitude_label = select_magnitude(event)
    if magnitude < 3.0:
        raise ValueError(
            f"Event {event['id']} is {magnitude_label} {magnitude:.1f}, below M3."
        )

    origin = UTCDateTime(event["date"])
    location = event["location"]
    picks: dict = location["picks"]
    bulletin_stations = set(picks)
    starttime = origin - args.download_before
    endtime = origin + args.download_after

    output_dir = args.output_dir or Path.cwd() / f"event_{event['id']}"
    output_dir.mkdir(parents=True, exist_ok=True)

    client = Client(
        FDSN_BASE_URL,
        timeout=120,
        service_mappings={
            "station": FDSN_BASE_URL + "/fdsnws/station/1",
            "dataselect": FDSN_BASE_URL + "/fdsnws/dataselect/1",
        },
        _discover_services=False,
    )
    inventory = client.get_stations(
        station=",".join(sorted(bulletin_stations)),
        starttime=starttime,
        endtime=endtime,
        level="response",
    )

    families = choose_channel_families(
        inventory, bulletin_stations, args.require_three_components
    )
    no_metadata = sorted(bulletin_stations - set(families))
    raw = download_waveforms(client, families, starttime, endtime)
    if not raw:
        raise RuntimeError("INGV returned no usable waveform data.")
    clear_mseed_encoding(raw)
    raw.write(
        str(output_dir / f"event_{event['id']}_all_available_raw.mseed"),
        format="MSEED",
    )

    records: list[dict] = []
    velocity_stream = Stream()
    for station in sorted(families):
        family = families[station]
        trace = get_vertical_trace(raw, family)
        if trace is None:
            continue
        trace.trim(starttime, endtime, pad=False)
        trace, response_removed, units = process_trace(trace, inventory, args)
        if response_removed:
            velocity_stream += trace.copy()

        distance_m, _, _ = gps2dist_azimuth(
            float(location["latitude"]),
            float(location["longitude"]),
            family["latitude"],
            family["longitude"],
        )
        records.append(
            {
                "station": station,
                "network": family["network"],
                "location": family["location"],
                "channel": family["prefix"] + "Z",
                "distance_km": distance_m / 1000.0,
                "trace": trace,
                "response_removed": response_removed,
                "units": units,
            }
        )

    if not records:
        raise RuntimeError("Waveforms were downloaded, but no vertical trace was usable.")

    if velocity_stream:
        velocity_stream.sort()
        clear_mseed_encoding(velocity_stream)
        velocity_stream.write(
            str(output_dir / f"event_{event['id']}_vertical_velocity.mseed"),
            format="MSEED",
        )

    records.sort(key=lambda item: item["distance_km"])
    write_station_table(
        output_dir / f"event_{event['id']}_picks_and_distances.csv",
        records,
        picks,
        origin,
    )
    plot_record_section(
        records,
        picks,
        origin,
        event,
        magnitude,
        magnitude_label,
        args,
        output_dir,
    )
    plot_record_section(
        records,
        picks,
        origin,
        event,
        magnitude,
        magnitude_label,
        args,
        output_dir,
        plot_before=args.pre_event_plot_before,
        plot_after=args.pre_event_plot_after,
        output_suffix="pre_event_distance_section",
    )
    plot_record_section(
        records,
        picks,
        origin,
        event,
        magnitude,
        magnitude_label,
        args,
        output_dir,
        plot_before=ONE_HOUR_PLOT_BEFORE,
        plot_after=ONE_HOUR_PLOT_AFTER,
        output_suffix="one_hour_distance_section",
    )
    plot_record_section(
        records,
        picks,
        origin,
        event,
        magnitude,
        magnitude_label,
        args,
        output_dir,
        plot_before=TWENTY_MINUTE_PLOT_BEFORE,
        plot_after=TWENTY_MINUTE_PLOT_AFTER,
        output_suffix="twenty_minute_distance_section",
    )

    plotted = {record["station"] for record in records}
    no_waveform = sorted(set(families) - plotted)

    print(f"GOSSIP event: {event['id']}")
    print(f"Origin UTC: {origin.isoformat()}")
    print(f"Magnitude: {magnitude_label} {magnitude:.1f}")
    print(f"Bulletin stations: {len(bulletin_stations)}")
    print(f"Downloaded/plotted stations: {len(records)}")
    print(
        "Stations without matching FDSN metadata: "
        + (", ".join(no_metadata) if no_metadata else "none")
    )
    print(
        "Stations without usable waveform: "
        + (", ".join(no_waveform) if no_waveform else "none")
    )
    print(f"Velocity traces: {len(velocity_stream)}")
    print(f"Outputs: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
