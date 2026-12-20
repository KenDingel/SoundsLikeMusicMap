"""Sounds Like: map your music library by how the audio actually sounds.

    python musicmap.py "C:\\Music"          # listen, group, open the map

Once cached:

    python musicmap.py build --k 30         # re-group without re-listening
    python musicmap.py name 4 "Tearout"     # rename a group
    python musicmap.py tag --write          # write group names to genre tags
    python musicmap.py playlists            # export one .m3u8 per group
    python musicmap.py serve                # reopen the map

Runs locally; no files or metadata are uploaded.
"""
import argparse, functools, itertools, json, os, sys, time, webbrowser
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

print = functools.partial(print, flush=True)

HERE = Path(__file__).parent
DATA = HERE / "data"
EMB, META, MAP = DATA / "emb.npy", DATA / "meta.json", DATA / "map.json"
BATCH = 16      # tracks per GPU forward (=48 windows, about 10GB of VRAM)
DECODERS = 12   # parallel ffmpeg threads
PREFETCH = 48   # tracks decoded ahead of the model, bounds RAM to about 280MB
KNN = 30        # "sounds like" neighbours stored per track
PORT = 8777


def load_map():
    if not MAP.exists():
        sys.exit("no map yet. run:  python musicmap.py \"C:\\path\\to\\music\"")
    return json.loads(MAP.read_text(encoding="utf8"))


def save_map(m):
    MAP.write_text(json.dumps(m, ensure_ascii=False), encoding="utf8")


# ---- listen ---------------------------------------------------------------

def ingest(roots, limit=0):
    """Embed every track under `roots`. Resumable: rerun after adding music and it
    only does the new files."""
    import numpy as np
    import embed

    DATA.mkdir(exist_ok=True)
    meta = json.loads(META.read_text(encoding="utf8")) if META.exists() else []
    vecs = list(np.load(EMB)) if EMB.exists() and meta else []
    done = {m["path"] for m in meta}
    todo = [p for p in embed.find_audio(roots) if str(p) not in done][:limit or None]
    print(f"{len(done)} already done, {len(todo)} to listen to")
    if not todo:
        return

    def save():
        np.save(EMB, np.array(vecs, dtype=np.float32))
        META.write_text(json.dumps(meta, indent=1), encoding="utf8")

    net, t0, bad, n, saved, top = embed.Maest(), time.monotonic(), 0, 0, 0, [["", 0]]
    it = iter(todo)
    with ThreadPoolExecutor(DECODERS) as pool:
        # keep PREFETCH decodes in flight at all times, including while the GPU is busy
        q = deque(pool.submit(embed.load, p) for p in itertools.islice(it, PREFETCH))
        while q:
            batch = []
            while q and len(batch) < BATCH:
                p, sec, w = q.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    q.append(pool.submit(embed.load, nxt))
                if w is None:
                    bad += 1
                    print(f"  could not read: {p.name}")
                else:
                    batch.append((p, sec, w))
            if not batch:
                continue
            for (p, sec, _), (v, top) in zip(batch, net.embed([b[2] for b in batch])):
                vecs.append(v)
                meta.append({"path": str(p), "name": p.name, "sec": sec, "top5": top})
            n += len(batch)
            if n - saved >= 100 or not q:
                save()
                saved, r = n, n / max(time.monotonic() - t0, 1e-6)
                print(f"{n}/{len(todo)}  {r:.1f}/s  "
                      f"{(len(todo)-n)/r/60:.0f} min left  last: {top[0][0]}")
    if meta:
        save()
    print(f"listened to {len(meta)} tracks, {bad} unreadable")


# ---- cluster --------------------------------------------------------------

def dedupe(meta, emb):
    """Same filename and roughly the same length = the same track in two folders."""
    seen, keep = set(), []
    for i, m in enumerate(meta):
        k = (Path(m["name"]).stem.lower(), round(m["sec"] / 5))
        if k not in seen:
            seen.add(k)
            keep.append(i)
    if len(keep) < len(meta):
        print(f"{len(meta)-len(keep)} duplicates ignored")
    return [meta[i] for i in keep], emb[keep]


def neighbours(emb, k=KNN):
    """Top-k cosine neighbours per track. Blocked so an N x N matrix never exists."""
    import numpy as np
    k = min(k, len(emb) - 1)
    out = np.empty((len(emb), k), dtype=np.int32)
    for a in range(0, len(emb), 512):
        s = emb[a:a + 512] @ emb.T           # vectors are L2-normed, so this is cosine
        for r in range(len(s)):
            s[r, a + r] = -2                 # never itself
        out[a:a + 512] = np.argpartition(-s, k, axis=1)[:, :k]
        for r in range(len(s)):
            out[a + r] = out[a + r][np.argsort(-s[r, out[a + r]])]
    return out


def name_cluster(members, meta, glob):
    """Name a cluster by its *distinctive* labels, not just its common ones.

    Weighting the in-cluster count by the share of that label's whole-library
    occurrences this cluster owns is what stops every bucket in a bass-heavy
    library from being called 'Dubstep'."""
    c = Counter(meta[i]["top5"][0][0].split("---")[-1] for i in members)
    return " / ".join(sorted(c, key=lambda l: -c[l] * c[l] / glob[l])[:2])


def build(k=0):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    if not META.exists():
        sys.exit("nothing listened to yet. run:  python musicmap.py \"C:\\path\\to\\music\"")
    meta = json.loads(META.read_text(encoding="utf8"))
    emb = np.load(EMB)
    assert len(meta) == len(emb), "data/meta.json and data/emb.npy are out of sync"
    meta, emb = dedupe(meta, emb)
    if len(meta) < 20:
        sys.exit(f"only {len(meta)} tracks, need at least 20 to make a map")

    root = Path(os.path.commonpath([m["path"] for m in meta]))
    if root.is_file():
        root = root.parent
    k = k or max(4, min(len(emb) // 70, 60))

    print("finding the shape of the library ...")
    p50 = PCA(n_components=min(50, len(emb) - 1)).fit_transform(emb)
    print(f"sorting into {k} groups ...")
    lab = KMeans(k, n_init=4, random_state=0).fit_predict(emb)  # normed -> cosine
    print("laying out the map (the slow bit, 1-3 minutes) ...")
    xy = TSNE(2, init="pca", perplexity=min(30, len(emb) // 4), n_jobs=-1).fit_transform(p50)
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0) + 1e-9)
    nn = neighbours(emb)

    glob = Counter(m["top5"][0][0].split("---")[-1] for m in meta)
    clusters = [{"id": int(c), "name": name_cluster(np.where(lab == c)[0], meta, glob),
                 "n": int((lab == c).sum())} for c in sorted(set(lab))]
    clusters.sort(key=lambda c: -c["n"])
    used = Counter()                          # two clusters can land on the same label
    for c in clusters:
        used[c["name"]] += 1
        if used[c["name"]] > 1:
            c["name"] += f" {used[c['name']]}"

    save_map({
        "root": str(root),
        "clusters": clusters,
        "tracks": [{
            "n": m["name"],
            "r": str(Path(m["path"]).relative_to(root)).replace("\\", "/"),
            "s": m["sec"],
            "g": [[t.split("---")[-1], p] for t, p in m["top5"][:3]],
            "c": int(lab[i]),
            "x": round(float(xy[i][0]), 4), "y": round(float(xy[i][1]), 4),
            "k": nn[i].tolist(),
        } for i, m in enumerate(meta)],
    })

    for c in clusters:
        ex = [meta[i]["name"][:52] for i in np.where(lab == c["id"])[0][:2]]
        print(f"  {c['n']:5}  {c['name']:<34} {' | '.join(ex)}")


# ---- use it ---------------------------------------------------------------

def rename(cid, name):
    m = load_map()
    for c in m["clusters"]:
        if c["id"] == cid:
            print(f"[{cid}] {c['name']}  ->  {name}")
            c["name"] = name
            return save_map(m)
    sys.exit(f"no cluster {cid}")


def tag(write=False, field="genre"):
    """Write each cluster's name into its tracks' tags. Dry run unless --write."""
    import mutagen
    m = load_map()
    root, names = Path(m["root"]), {c["id"]: c["name"] for c in m["clusters"]}
    if not write:
        print("DRY RUN, nothing will be changed. add --write to actually do it.\n")
        for c in sorted(m["clusters"], key=lambda c: c["name"]):
            print(f"  {c['n']:5} files  {field} = {c['name']}")
        return print(f"\n{len(m['tracks'])} files would be changed. "
                     f"back your library up first, then: python musicmap.py tag --write")

    ok = bad = 0
    for t in m["tracks"]:
        p = root / t["r"]
        try:
            f = mutagen.File(p, easy=True)
            if f is None:
                raise ValueError("unsupported format")
            f[field] = names[t["c"]]
            f.save()
            ok += 1
        except Exception as e:
            bad += 1
            print(f"  skipped {p.name}: {e}")
            if ok == 0 and bad == 10:
                # ten in a row and none working: it is the field, not the files
                sys.exit(f"\nnothing is accepting --field {field}. "
                         f"'genre' and 'grouping' work almost everywhere.")
    print(f"\ntagged {ok} files, skipped {bad}")


def playlists():
    m = load_map()
    root, out = Path(m["root"]), DATA / "playlists"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.m3u8"):
        f.unlink()
    by = {}
    for t in m["tracks"]:
        by.setdefault(t["c"], []).append(root / t["r"])
    for c in m["clusters"]:
        safe = "".join(ch if ch not in '\\/:*?"<>|' else "-" for ch in c["name"]).strip()
        (out / f"{safe}.m3u8").write_text(
            "#EXTM3U\n" + "\n".join(str(p) for p in by.get(c["id"], [])), encoding="utf8")
    print(f"{len(m['clusters'])} playlists -> {out}\ndrag them into your DJ software or player")


def serve():
    m = load_map()
    root = Path(m["root"]).resolve()
    allowed = {t["r"] for t in m["tracks"]}

    class H(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            p = unquote(urlparse(path).path)
            if p in ("/", "/app.html"):
                return str(HERE / "app.html")
            if p == "/data/map.json":
                return str(MAP)
            if p.startswith("/audio/"):
                rel = p[len("/audio/"):].lstrip("/")
                if rel not in allowed:
                    return ""
                rel_path = Path(rel)
                if rel_path.is_absolute() or rel_path.drive:
                    return ""
                try:
                    cand = (root / rel_path).resolve()
                except (OSError, ValueError):
                    return ""
                return str(cand) if cand.is_relative_to(root) and cand.is_file() else ""
            return ""

        def log_message(self, *a):
            pass

    class S(ThreadingHTTPServer):
        # Windows lets two sockets share a port under SO_REUSEADDR and then picks a
        # winner at random, so a second instance binds "fine" and serves nothing.
        allow_reuse_address = os.name != "nt"

    for port in range(PORT, PORT + 10):     # something else may already have 8777
        try:
            httpd = S(("127.0.0.1", port), H)
            break
        except OSError:
            continue
    else:
        sys.exit(f"ports {PORT}-{PORT+9} are all busy")

    url = f"http://localhost:{port}/"
    print(f"map:   {url}\nmusic: {root}\nctrl-c to stop")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


# ---- cli ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Map your music library by how it actually sounds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='first run:  python musicmap.py "C:\\Users\\you\\Music"')
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("ingest", help="listen to a folder of music (resumable)")
    p.add_argument("folders", nargs="+")
    p.add_argument("--limit", type=int, default=0, help="stop after N new tracks")

    p = sub.add_parser("build", help="re-cluster what has already been listened to")
    p.add_argument("--k", type=int, default=0, help="number of groups (default: auto)")

    p = sub.add_parser("name", help="rename a cluster")
    p.add_argument("id", type=int)
    p.add_argument("name")

    p = sub.add_parser("tag", help="write cluster names into the files' tags")
    p.add_argument("--write", action="store_true", help="actually modify files")
    p.add_argument("--field", default="genre", help="tag to write (default: genre)")

    sub.add_parser("playlists", help="one .m3u8 per cluster")
    sub.add_parser("serve", help="open the map in a browser")

    p = sub.add_parser("selftest", help="check the model is working")
    p.add_argument("folder")

    # bare folders, no subcommand: do the whole thing
    if len(sys.argv) > 1 and sys.argv[1] not in sub.choices and not sys.argv[1].startswith("-"):
        folders = sys.argv[1:]
        for f in folders:
            if not Path(f).is_dir():
                sys.exit(f"not a folder: {f}")
        ingest(folders)
        if not META.exists():
            sys.exit("no readable audio files found")
        if not MAP.exists() or MAP.stat().st_mtime < META.stat().st_mtime:
            build()          # nothing new to listen to and the map is current: just open it
        return serve()

    a = ap.parse_args()
    if a.cmd == "ingest":
        ingest(a.folders, a.limit)
    elif a.cmd == "build":
        build(a.k)
    elif a.cmd == "name":
        rename(a.id, a.name)
    elif a.cmd == "tag":
        tag(a.write, a.field)
    elif a.cmd == "playlists":
        playlists()
    elif a.cmd == "serve":
        serve()
    elif a.cmd == "selftest":
        import embed
        embed.selftest(a.folder)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
