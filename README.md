# Sounds Like

Map your local music folders by how each track sounds, ignoring filenames and genre tags.

Sounds Like analyzes the audio in your chosen folders, groups similar tracks together, and opens an interactive 2D map in your browser. Click any dot to listen and see up to 30 tracks that sound closest to it. Everything runs locally; nothing is uploaded.

![Map overview showing clustered tracks and similar matches](screenshots/overview.png)

## Quick start

**Requirements:** Python 3.10+ and `ffmpeg`. The first run downloads roughly 3 GB (PyTorch and the audio model) once. You need at least 20 readable tracks to build a map.

### Windows

1. Download and unzip this repository (or clone it).
2. Double-click `run.bat` (installs `ffmpeg` via `winget` if missing, creates `.venv`, and installs dependencies with CUDA when an NVIDIA GPU is detected).
3. Drag your music folder into the terminal window and press Enter.

### macOS / Linux

```bash
bash run.sh ~/Music
```

### GPU vs. CPU speed

An NVIDIA GPU speeds up audio embedding by roughly 30x (~5 tracks/sec on an RTX 3090). On a CPU, install dependencies into `.venv` first (`pip install -r requirements.txt`) and test a small slice:

```bash
python musicmap.py ingest "/path/to/music" --limit 300
python musicmap.py build
python musicmap.py serve
```

## Using the map

- **Zoom and pan:** scroll to zoom, click and drag to pan.
- **Play and explore:** click any dot to play the track and list up to 30 closest audio neighbors in the right panel.
- **Filter by group:** click a group in the left sidebar to isolate it on the map.

![Filtering the map to a single group](screenshots/group-filter.png)

- **Search live:** type in the search box to highlight matching filenames across every group.

![Searching tracks across groups on the map](screenshots/search.png)

## Commands

Audio analysis runs once and is cached in `data/`. Re-grouping, renaming, and exporting playlists do not re-analyze your audio.

If you used `run.bat` or `run.sh`, activate `.venv` before running CLI commands directly (Windows: `.venv\Scripts\activate`; macOS/Linux: `source .venv/bin/activate`).

| Command | What it does |
| --- | --- |
| `python musicmap.py <folder> [...]` | Analyze new tracks, build the map if needed, and open it in the browser |
| `python musicmap.py ingest <folder> [--limit N]` | Analyze tracks (resumable; skips files already processed) |
| `python musicmap.py build [--k N]` | Re-group cached tracks and rebuild the 2D map (`--k` sets group count; resets custom names) |
| `python musicmap.py name <id> "<name>"` | Rename a group using its `#id` from the sidebar |
| `python musicmap.py serve` | Open the saved map in your browser |
| `python musicmap.py playlists` | Export one `.m3u8` playlist per group into `data/playlists/` (replaces existing `.m3u8` files there) |
| `python musicmap.py tag [--field F] [--write]` | Preview or write group names into file metadata tags |
| `python musicmap.py selftest <folder>` | Sanity-check that the model separates distinct tracks |

Common follow-up workflow:

```bash
# Re-group into 30 clusters without re-analyzing audio
python musicmap.py build --k 30

# Rename group #4 (number shown next to each group in the sidebar)
python musicmap.py name 4 "Tearout"

# Reopen the browser UI
python musicmap.py serve

# Export .m3u8 playlists to data/playlists/
python musicmap.py playlists
```

### Adding new music later

Run `ingest` on your folder again (only new files are analyzed), then rebuild the map. Note that `build` generates fresh groups and resets custom names set with `name`:

```bash
python musicmap.py ingest "/path/to/music"
python musicmap.py build
```

## Writing group names to file tags

Once you have named your groups, you can write those names into your files' `genre` tag so they show up in Rekordbox, Serato, Traktor, or any music player.

```bash
# Dry run: prints what would change without modifying any files
python musicmap.py tag

# Write the tags to disk (back up your library first)
python musicmap.py tag --write

# Keep existing genres and write to the grouping tag instead
python musicmap.py tag --field grouping --write
```

Supported for tagging: MP3, FLAC, M4A, and OGG. Unsupported formats (such as most WAV files) are skipped and reported.

## How it works

1. **Decode:** `ffmpeg` pulls three 30-second mono 16 kHz windows from the middle of each track (skipping intro/outro).
2. **Embed:** [MAEST](https://huggingface.co/mtg-upf/discogs-maest-30s-pw-129e) (trained on 3.3M Discogs tracks) converts those windows into one L2-normalized 768-dimension vector per track.
3. **Group and map:** k-means clusters the vectors into groups, PCA + t-SNE projects them to 2D coordinates, and cosine similarity finds each track's top 30 neighbors.
4. **Initial names:** Each group gets a starting name from MAEST's Discogs labels, weighted by distinctiveness so common styles do not label every cluster the same way.

## Local files

Everything generated by the tool is stored under `data/` next to the script:

- `data/emb.npy`: audio embedding vectors (one per track)
- `data/meta.json`: file paths, durations, and top Discogs label scores
- `data/map.json`: groups, 2D coordinates, and neighbors served to the browser
- `data/playlists/`: exported `.m3u8` playlists

Delete those files (or `data/`) to start fresh. Your audio files are never modified unless you run `tag --write`.

## Known limits

- Requires at least 20 readable tracks to build a map.
- t-SNE 2D coordinates vary between runs; cluster assignments stay stable.
- Grouping reflects production and texture rather than lyrics, vocals, or release era.
- WAV files generally cannot store standard genre tags, so `tag` skips them.
- Tested up to ~9,000 tracks; single-pass t-SNE slows down significantly past 50,000 tracks.

## License

Code in this repository is licensed under [MIT](LICENSE). The pretrained [MAEST model weights](https://huggingface.co/mtg-upf/discogs-maest-30s-pw-129e) downloaded at runtime are licensed under CC-BY-NC-SA-4.0 (non-commercial use).
