"""Validate delivery files, FFprobe metadata, decoding, and review frames."""

import argparse
from array import array
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
from tempfile import TemporaryDirectory
import wave

from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

STEMS = {
    "midterm": ("ict-bisang-midterm-demo-ko", 165, 180),
    "full": ("ict-bisang-full-demo-ko", 210, 300),
}
EXPECTED = {
    "01-login", "02-registration", "03-dashboard", "04-inspection-upload",
    "05-inspection-processing", "06-inspection-result", "07-roi-evidence", "08-human-review",
    "09-review-history", "10-data-import-mapping", "11-data-import-preview",
    "12-data-import-completed", "13-analytics", "14-data-management", "15-export",
    "16-model-management", "17-user-management", "18-audit-log", "19-public-https",
}


def run(*args):
    return subprocess.run([str(x) for x in args], check=True, capture_output=True,
                          encoding="utf-8", errors="replace")


def atom_order(file):
    atoms = []
    with file.open("rb") as stream:
        limit = file.stat().st_size
        while stream.tell() + 8 <= limit:
            start = stream.tell()
            length, kind = struct.unpack(">I4s", stream.read(8))
            if length == 1:
                length = struct.unpack(">Q", stream.read(8))[0]
            if length == 0:
                length = limit - start
            if length < 8 or start + length > limit:
                raise ValueError("Invalid MP4 box size.")
            atoms.append(kind)
            stream.seek(start + length)
    return atoms


def srt_seconds(stamp):
    h, m, tail = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(tail.replace(",", "."))


def subtitles(file, duration):
    blocks = file.read_text(encoding="utf-8-sig").strip().split("\n\n")
    stop = 0
    for index, block in enumerate(blocks, 1):
        number, times, *lines = block.splitlines()
        assert number == str(index) and 1 <= len(lines) <= 2
        start, end = map(srt_seconds, times.split(" --> "))
        assert stop <= start < end <= duration
        stop = end
    return len(blocks)


def audio_cues(video, srt_file, ffmpeg):
    cues = srt_file.read_text(encoding="utf-8-sig").strip().split("\n\n")
    with TemporaryDirectory(prefix="ict-demo-audio-") as directory:
        soundtrack = Path(directory) / "soundtrack.wav"
        run(ffmpeg, "-v", "error", "-i", video, "-map", "0:a:0", "-ac", 1,
            "-ar", 16000, "-c:a", "pcm_s16le", soundtrack)
        with wave.open(str(soundtrack), "rb") as audio:
            assert audio.getframerate() == 16000
            for cue in cues:
                interval = cue.splitlines()[1]
                start, end = map(srt_seconds, interval.split(" --> "))
                audio.setpos(round(start * 16000))
                samples = array("h", audio.readframes(round((end - start) * 16000)))
                assert samples and max(map(abs, samples)) >= 512, interval
    return len(cues)



def contact_sheet(frames, destination):
    cell_x, cell_y = 640, 390
    rows = (len(frames) + 2) // 3
    sheet = Image.new("RGB", (3 * cell_x, rows * cell_y), "#101F35")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 19)
    for i, (src, label) in enumerate(frames):
        x, y = (i % 3) * cell_x, (i // 3) * cell_y
        with Image.open(src) as frame:
            sheet.paste(frame.resize((cell_x, 360), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 12, y + 362), label, font=font, fill="white")
    sheet.save(destination)


def check_media(root, version, ffmpeg, ffprobe, silent):
    stem, minimum, maximum = STEMS[version]
    directory = root / "verification"
    video = root / "videos" / (stem + ".mp4")
    metadata = json.loads(run(ffprobe, "-v", "error", "-show_format", "-show_streams",
                              "-of", "json", video).stdout)
    metadata["format"]["filename"] = video.name
    assert "mp4" in metadata["format"]["format_name"].split(",")
    streams = metadata["streams"]
    assert [stream["codec_type"] for stream in streams] == (["video"] if silent else ["video", "audio"])
    visual = streams[0]
    assert (visual["codec_name"], visual["width"], visual["height"], visual["pix_fmt"]) == (
        "h264", 1920, 1080, "yuv420p")
    assert visual["r_frame_rate"] == "30/1" and visual["display_aspect_ratio"] == "16:9"
    if not silent:
        assert streams[1]["codec_name"] == "aac"
    actual = float(metadata["format"]["duration"])
    assert minimum <= actual <= maximum
    chapters = json.loads((directory / (version + "-timeline.json")).read_text(encoding="utf-8"))
    assert abs(sum(chapter["duration"] for chapter in chapters) - actual) < 0.1
    atoms = atom_order(video)
    assert atoms[0] == b"ftyp" and atoms.index(b"moov") < atoms.index(b"mdat")
    srt_file = root / "subtitles" / (stem + ".srt")
    cue_count = subtitles(srt_file, actual)
    (directory / (version + "-ffprobe.json")).write_text(json.dumps(metadata, indent=2) + "\n")
    arguments = ["-af", "volumedetect,loudnorm=I=-16:TP=-2:LRA=9:print_format=json"] if not silent else []
    decoded = run(ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-xerror", "-i", video, "-vf",
                  "blackdetect=d=0.12:pix_th=0.10:pic_th=0.985", *arguments, "-f", "null", "-")
    log = decoded.stderr
    assert "black_start:" not in log
    levels = None
    if not silent:
        peak = re.search(r"max_volume: ([-\d.]+) dB", log)
        loudness = re.search(r'\{[\s\S]*?"input_i"[\s\S]*?\}', log)
        assert peak and -18 < float(peak.group(1)) < -0.1 and loudness
        levels = json.loads(loudness.group(0))
        assert -21 <= float(levels["input_i"]) <= -13 and float(levels["input_tp"]) < 0
    synchronized_cues = None if silent else audio_cues(video, srt_file, ffmpeg)
    dest = directory / "frames" / version
    dest.mkdir(parents=True, exist_ok=True)
    frames = []
    for chapter in chapters:
        fraction = {"approval": 0.09, "inference": 0.23}.get(chapter["id"], 0.65)
        t = chapter["start"] + chapter["duration"] * fraction
        file = dest / f"{chapter['start']:03}-{chapter['id']}.png"
        run(ffmpeg, "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video, "-frames:v", 1, file)
        frames.append((file, f"{chapter['start']:03}s  {chapter['id']}"))
    contact_sheet(frames, directory / (version + "-contact.png"))
    return {
        "file": video.name, "seconds": actual, "bytes": video.stat().st_size,
        "video": "H.264 1920×1080 30 fps yuv420p", "audio": None if silent else "AAC 48 kHz mono",
        "faststart": True, "fullDecode": "Passed", "unexpectedBlackIntervals": 0,
        "narrationLevels": levels, "subtitleCues": cue_count, "audibleSubtitleIntervals": synchronized_cues,
        "chapterFrames": len(frames),
    }


def export_check(root):
    book = load_workbook(root / "verification" / "filtered-synthetic-export.xlsx", read_only=True)
    try:
        header, *rows = list(book["Inspections"].values)
        data = [dict(zip(header, row, strict=True)) for row in rows]
        assert len(data) == 20
        assert {row["source_kind"] for row in data} == {"spreadsheet"}
        assert all(str(row["source_id"]).startswith("synthetic-") for row in data)
        counts = Counter(row["external_judgment"] for row in data)
        assert counts == {"normal": 10, "defective": 10}
        return dict(counts)
    finally:
        book.close()


def delivery_files(root):
    folders = ("inputs", "videos", "subtitles", "narration", "screenshots", "raw-recordings",
               "presentation-evidence", "scripts", "verification")
    files = [path for directory in folders for path in (root / directory).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts]
    return sorted(files + [root / "README.md"] if (root / "README.md").exists() else files)


def check_secrets(root, session):
    accounts = json.loads((session / "local-credentials.json").read_text(encoding="utf-8"))
    secrets = [attrs["password"].encode() for attrs in accounts["accounts"].values()]
    for path in delivery_files(root):
        data = path.read_bytes()
        assert not any(secret in data for secret in secrets), path.name


def checksums(root):
    lines = []
    for file in delivery_files(root):
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {file.relative_to(root).as_posix()}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--checksums-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.checksums_only:
        result = {}
        for version in STEMS:
            print("Decoding and checking", version, flush=True)
            result[version] = check_media(root, version, args.ffmpeg, args.ffprobe, args.silent)
        shots = {path.stem: path for path in (root / "screenshots/originals").glob("*.png")}
        assert EXPECTED <= shots.keys(), EXPECTED - shots.keys()
        for path in shots.values():
            with Image.open(path) as image:
                assert image.size == (1920, 1080)
                image.verify()
        result["screenshots"] = {"required": len(EXPECTED), "actual": len(shots), "size": "1920×1080"}
        result["filteredExport"] = export_check(root)
        database = args.session.resolve() / "app/db/inspection.sqlite3"
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
            assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        result["sqliteIntegrityAndForeignKeys"] = "Passed"
        check_secrets(root, args.session)
        result["exactDemoSecretByteScan"] = "Passed"
        (root / "verification" / "automated-results.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=True), flush=True)
    checksums(root)


if __name__ == "__main__":
    main()
