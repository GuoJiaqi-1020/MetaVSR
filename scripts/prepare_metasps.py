"""Rebuild MetaSPS HR and LR clips and pair them with the released edge maps."""
import argparse
import csv
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download, snapshot_download


DATASET = "Jacky1020/MetaSPS"
EDGE_LEVELS = (1, 2, 5, 10, 20, 100)
RATE_COLUMNS = ("clip", "video_level", "edge_level", "R_video", "R_meta", "R_total")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rates(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(RATE_COLUMNS)
        writer.writerows(records)
        means = [sum(row[i] for row in records) / len(records) for i in (3, 4, 5)]
        writer.writerow(["MEAN", *records[0][1:3], *(f"{n:.3f}" for n in means)])


def edge_file(clip, level):
    return Path("edge/Metadata_") / f"f_edge_{level}" / f"{Path(clip).stem}_top{level}p.mkv"


def fetch_source(row, folder, ffmpeg, offline):
    video_id = row["youtube_id"]
    for ext in (".mkv", ".mp4", ".webm"):
        existing = folder / (video_id + ext)
        if existing.is_file():
            return existing
    if offline:
        raise FileNotFoundError(f"Place source {video_id} in {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    fast = int(row["frame_step"]) == 2
    fps = "[fps>=50]" if fast else "[fps<=35]"
    fmt = f"{row['youtube_format']}/bestvideo[height>=720]{fps}/best[height>=720]{fps}"
    target = folder / (video_id + ".mkv")
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        download = Path(scratch) / (video_id + ".%(ext)s")
        command = ["yt-dlp", "--ignore-config", "--no-playlist", "--no-progress",
                   "-f", fmt, "--remux-video", "mkv", "--ffmpeg-location", str(Path(ffmpeg).parent),
                   "-o", str(download), row["source_url"]]
        if shutil.which("node"):
            command[1:1] = ["--js-runtimes", "node"]
        subprocess.run(command, check=True)
        (Path(scratch) / target.name).replace(target)
    return target


def encode(ffmpeg, args):
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-threads", "6",
                    "-filter_threads", "2", *map(str, args)], check=True)


def crop(ffmpeg, row, source, output):
    start = int(row["crop_start_index"])
    fps = int(row["index_fps"])
    count = int(row["frames"])
    step = int(row["frame_step"])
    if step == 2:
        seek = ["-ss", f"{start / fps:.12f}"]
        select = f"select='not(mod(n,{step}))'"
        quality = ["-preset", "medium", "-crf", "23"]
    else:
        # Preserve the source timestamp grid when cropping 29.97 fps footage at 30 fps.
        seek = ["-ss", str(max(0, start / fps - 2)), "-copyts"]
        select = f"fps={fps},trim=start_pts={start}:end_pts={start + count}"
        quality = ["-preset", "ultrafast", "-crf", "0"]
    output_fps = row["output_fps"]
    vf = f"{select},setpts=N/{output_fps}/TB,scale=1280:720:flags=bicubic"
    encode(ffmpeg, [*seek, "-i", source, "-vf", vf, "-r", output_fps, "-frames:v", count,
                    "-an", "-c:v", "libx264", *quality, "-threads", "22", output])


def restore_hr(archive, row, output):
    member = "GT-Video/" + row["clip"]
    with zipfile.ZipFile(archive) as zipped, zipped.open(member) as source, output.open("wb") as dest:
        shutil.copyfileobj(source, dest)
    with output.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != row["reference_mkv_sha256"]:
            raise ValueError(f"{member} differs from the archived HR file in source_clips.csv")


def hr_frames_match(ffmpeg, path, expected):
    digest = subprocess.check_output(
        [ffmpeg, "-nostdin", "-v", "error", "-threads", "3", "-i", str(path), "-map", "0:v:0",
         "-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-threads", "1", "-f", "hash", "-hash", "sha256", "-"],
        text=True,
    )
    return digest.strip() == f"SHA256={expected}"


def downsample(ffmpeg, source, output):
    encode(ffmpeg, ["-i", source, "-vf", "scale=320:180:flags=lanczos", "-c:v",
                    "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-an", "-threads", "6", output])


def compress(ffmpeg, source, output, bps):
    encode(ffmpeg, ["-i", source, "-an", "-c:v", "libx264", "-preset", "medium",
                    "-b:v", bps, "-minrate", bps, "-maxrate", bps, "-bufsize", bps,
                    "-x264-params", "nal-hrd=cbr:filler=1:force-cfr=1", "-threads", "6", output])


def transform_frames(ffmpeg, source, destination, operation):
    cap = cv2.VideoCapture(str(source))
    args = [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "320x180", "-r", "8", "-i", "-", "-an", "-c:v", "libx264",
            "-crf", "0", "-preset", "medium", "-pix_fmt", "yuv444p", "-g", "1",
            "-sc_threshold", "0", "-threads", "6", str(destination)]
    frames = 0
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    proc.stdin.write(operation(frame).tobytes())
                    frames += 1
            if proc.wait() or frames != 32:
                raise RuntimeError(f"Expected 32 frames in {source}, decoded {frames}")
    finally:
        cap.release()


def degrade(ffmpeg, source, output, intermediate, noise, seed):
    sigma, kernel, blur_sigma = (10, 5, 0.8) if noise == "light" else (20, 7, 1.2)
    rng = np.random.RandomState(seed)

    def add_noise(frame):
        gray = rng.randn(*frame.shape[:2]).astype(np.float32) * sigma
        return np.clip(frame.astype(np.float32) + gray[:, :, None], 0, 255).astype(np.uint8)

    transform_frames(ffmpeg, source, intermediate, add_noise)
    transform_frames(ffmpeg, intermediate, output,
                     lambda frame: cv2.GaussianBlur(frame, (kernel, kernel), blur_sigma))


def prepare(args):
    root = args.root
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        raise SystemExit("Install FFmpeg with libx264 and AV1 decoding, or set --ffmpeg.")
    source_dir = (args.source_dir or root / ".sources").resolve()
    if not args.offline:
        revision = HfApi().dataset_info(DATASET, revision=args.revision).sha
        hf_hub_download(DATASET, "source_clips.csv", repo_type="dataset", revision=revision, local_dir=root)
    rows = read_rows(root / "source_clips.csv")
    if args.clip:
        rows = [r for r in rows if r["clip"] == args.clip]
        if not rows:
            raise SystemExit(f"Unknown MetaSPS clip: {args.clip}")
    if not args.offline:
        paths = [edge_file(r["clip"], args.edge_level).as_posix() for r in rows]
        snapshot_download(DATASET, repo_type="dataset", revision=revision, local_dir=root,
                          allow_patterns=["compressed_sizes.csv", *paths])
    # The edge stream is unchanged when exploring arbitrary video bitrates.
    metadata_size = {r["clip"]: int(r["R_meta"]) for r in read_rows(root / "compressed_sizes.csv")
                     if int(r["video_level"]) == 50 and int(r["edge_level"]) == args.edge_level}
    sources = {}
    if args.hr_zip is None:
        for row in rows:
            if row["youtube_id"] not in sources:
                sources[row["youtube_id"]] = fetch_source(row, source_dir, ffmpeg, args.offline)
    cv2.setNumThreads(1)

    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as temp:
        stage = Path(temp)
        gt_dir = Path("GT-Video")
        clean_dir = Path("LQ_VID/clean") / str(args.video_level)
        lq_dir = Path("LQ_VID") / args.noise / str(args.video_level)
        for directory in {gt_dir, clean_dir, lq_dir, Path("rates/local"), Path("work")}:
            (stage / directory).mkdir(parents=True, exist_ok=True)

        def make_clip(row):
            clip = row["clip"]
            edge = edge_file(clip, args.edge_level)
            if not (root / edge).is_file():
                raise FileNotFoundError(root / edge)
            gt, clean, lq = (stage / d / clip for d in (gt_dir, clean_dir, lq_dir))
            work = stage / "work" / clip
            work.mkdir()
            if args.hr_zip is None:
                crop(ffmpeg, row, sources[row["youtube_id"]], gt)
                exact = hr_frames_match(ffmpeg, gt, row["gt_frames_sha256"])
            else:
                restore_hr(args.hr_zip, row, gt)
                exact = True
            reference = clean if args.video_level == 100 else work / "reference.mkv"
            downsample(ffmpeg, gt, reference)
            if args.video_level != 100:
                bps = round(int(row["reference_bps"]) * args.video_level / 100)
                compress(ffmpeg, reference, clean, bps)
            if args.noise != "clean":
                degrade(ffmpeg, clean, lq, work / "noisy.mkv", args.noise, int(row["noise_seed"]))
            else:
                cap = cv2.VideoCapture(str(clean))
                try:
                    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != int(row["frames"]):
                        raise RuntimeError(f"Incomplete clip: {clip}")
                finally:
                    cap.release()
            video, meta = clean.stat().st_size, metadata_size[clip]
            status = "matched" if exact else "differs"
            print(f"{clip}  HR reference={status}  R_video={video}  R_meta={meta}", flush=True)
            return [clip, args.video_level, args.edge_level, video, meta, video + meta], exact

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            records, exact = zip(*pool.map(make_clip, rows))
        rates = Path("rates/local") / f"video_{args.video_level}_edge_{args.edge_level}_{args.noise}.csv"
        write_rates(stage / rates, records)
        for directory in {gt_dir, clean_dir, lq_dir, rates.parent}:
            (root / directory).mkdir(parents=True, exist_ok=True)
            for path in (stage / directory).iterdir():
                path.replace(root / directory / path.name)
        paths = {"GT.txt": [gt_dir / r["clip"] for r in rows],
                 "LQ.txt": [lq_dir / r["clip"] for r in rows],
                 "Metadata.txt": [edge_file(r["clip"], args.edge_level) for r in rows]}
        for name, values in paths.items():
            (stage / name).write_text("".join(p.as_posix() + "\n" for p in values))
            (stage / name).replace(root / name)
    print(f"{len(rows)} clips ready in {root}. HR reference matches: {sum(exact)}/{len(rows)}. Measured sizes: {rates}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/test/MetaSPS"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-dir", type=Path, help="Reuse source videos named <YouTube ID>.mkv, .mp4 or .webm")
    source.add_argument("--hr-zip", type=Path, help="Use the original GT-Video/*.mkv from a MetaSPS HR archive")
    parser.add_argument("--video-level", type=int, default=50, metavar="PERCENT",
                        help="Target percent of each clip's reference LR bitrate, 1–100 (default: 50)")
    parser.add_argument("--edge-level", type=int, choices=EDGE_LEVELS, default=10)
    parser.add_argument("--noise", choices=("clean", "light", "heavy"), default="light")
    parser.add_argument("--clip", help="Prepare one MKV filename from source_clips.csv in a separate --root")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--revision", default="main", help="Hugging Face dataset revision")
    parser.add_argument("--offline", action="store_true", help="Use local source videos, edge maps and rate table")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable")
    args = parser.parse_args()
    if not 1 <= args.video_level <= 100 or args.jobs < 1:
        parser.error("--video-level must be 1–100 and --jobs must be positive")
    if args.hr_zip is not None and not args.hr_zip.is_file():
        parser.error(f"HR archive does not exist: {args.hr_zip}")
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.root / ".prepare.lock")):
        prepare(args)


if __name__ == "__main__":
    main()
