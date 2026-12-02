This script downloads an INGV GOSSIP event bulletin and the corresponding waveform data from the INGV FDSN service, processes the vertical components, and creates distance-sorted waveform plots with bulletin P- and S-arrival markers.

## Processing

For each bulletin station, the script selects an available channel family (`HH`, `EH`, `BH`, `SH`, `HN`, or `EN`, in that order), downloads the requested origin-relative time range, and saves the raw data. Each usable vertical trace is then:

1. merged and trimmed;
2. demeaned, linearly detrended, and tapered (5% cosine taper);
3. corrected to velocity (`m/s`) when the instrument response can be removed;
4. band-pass filtered (default: 1–15 Hz); 
5. sorted by distance and normalized independently for plotting.


## Output files

 `event_<ID>_all_available_raw.mseed` : All downloaded raw channels 
 `event_<ID>_vertical_velocity.mseed` : Processed vertical traces
 `event_<ID>_picks_and_distances.csv` : metadata
 `event_<ID>_distance_section.png` : Main plot −2 to +25 s 
 `event_<ID>_pre_event_distance_section.png` : Pre-event plot; window: −900 to 0 s 
 `event_<ID>_one_hour_distance_section.png` : window: −3600 to +25 s 
 `event_<ID>_twenty_minute_distance_section.png` : window: −1200 to +25 s 


## Usage

python waveforms_download_plot_extend.py \
  --event-id 35846 \
  --year 2024 \
  --plot-before 600 \
  --plot-after 30
```


