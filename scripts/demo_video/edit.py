"""Edit the two Korean releases from timestamped browser recordings."""

import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import wave

from PIL import Image, ImageDraw, ImageFont

STEMS = {"midterm": "ict-bisang-midterm-demo-ko", "full": "ict-bisang-full-demo-ko"}
NAVY = "#101F35"
BG = "#F5F7FA"
BLUE = "#1D4ED8"
SKY = "#9EC5FF"
WHITE = "#FFFFFF"
WIDTH, HEIGHT = 1920, 1080
FPS = 30
SCRIPT = Path(__file__).resolve().parent
FONT_DIR = Path("C:/Windows/Fonts")
ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,Malgun Gothic,33,&H00FFFFFF,&H00FFFFFF,&H001F1A0F,&H001F1A0F,0,0,0,0,100,100,0,0,1,1,0,2,90,90,18,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("malgunbd.ttf" if bold else "malgun.ttf")), size)


def card(chapter, output, *, frame=False, trimmed=False):
    image = Image.new("RGB", (WIDTH, HEIGHT), NAVY if not frame else BG)
    draw = ImageDraw.Draw(image)
    if frame:
        draw.rectangle((0, 0, WIDTH, 43), fill=NAVY)
        draw.rectangle((0, 995, WIDTH, HEIGHT), fill=NAVY)
        label = chapter["label"] + (" · 추론 대기시간 단축 편집" if trimmed else "")
        draw.text((92, 5), label, font=font(25, True), fill=WHITE)
    else:
        draw.rectangle((116, 121, 191, 128), fill=SKY)
        draw.text((116, 150), "비상  |  충청권 ICT 프로젝트 과제 2", font=font(30, True), fill=SKY)
        if chapter["id"] == "title":
            draw.text((116, 262), "PCB 납땜부", font=font(112, True), fill=WHITE)
            draw.text((116, 398), "외관검사 지원 시스템", font=font(112, True), fill=WHITE)
            draw.text((120, 609), "AI 기반 외관불량 판정 및 검사데이터 정형화", font=font(46), fill="#E2EDFF")
            draw.text((120, 802), "ICT Inspection Application v0.2.0", font=font(30), fill=SKY)
        else:
            draw.text((116, 212), "구현 성과와 검증 범위", font=font(71, True), fill=WHITE)
            columns = [
                ("검사 지원", ("AI 모델 3종 결합 · 대표 불량 5종", "품질담당자 최종판정과 이력 보존",
                            "Windows 실행 패키지 · 공개 HTTPS")),
                ("Step 23 검증", ("요구사항 19개 충족 · 4개 부분 충족",
                                "Vultr 격리 CPU 개발 표본 약 7초",
                                "ict-bisang.kro.kr")),
            ]
            for x, (label, lines) in zip((120, 985), columns, strict=True):
                draw.text((x, 350), label, font=font(36, True), fill=SKY)
                for index, line in enumerate(lines):
                    draw.text((x, 415 + 65 * index), line, font=font(33), fill=WHITE)
            draw.line((120, 624, 1785, 624), fill="#4C6585", width=2)
            draw.text((120, 658), "연구용 MVP · 일반 이미지 정상 자동 확정 제한 · 기업 현장 검증 미완료",
                      font=font(32, True), fill="#FFE6AE")
            draw.text((120, 722), "독립 Final Test와 Verified Normal 미확보 · 외부 일반화 검증 제한",
                      font=font(28), fill="#E2EDFF")
            draw.text((120, 842), "PCB 사진: Fontana et al. (2024), Fig. 5 오른쪽 패널을 잘라 사용 · CC BY 4.0",
                      font=font(25), fill=SKY)
            draw.text((120, 885), "doi:10.3390/jmmp8030117", font=font(23), fill=SKY)
    image.save(output)


def stamp(seconds, *, ass=False):
    ms = round(seconds * (100 if ass else 1000))
    base = 100 if ass else 1000
    whole, remainder = divmod(ms, base)
    hours, whole = divmod(whole, 3600)
    minutes, seconds = divmod(whole, 60)
    if ass:
        return f"{hours}:{minutes:02}:{seconds:02}.{remainder:02}"
    return f"{hours:02}:{minutes:02}:{seconds:02},{remainder:03}"


DISPLAY = {
    "피제로": "P0",
    "에이아이": "AI",
    "알에프 디트르": "RF-DETR Large",
    "콘브넥스트": "ConvNeXt V2-Tiny",
    "패치코어": "Sharded PatchCore",
    "오케이와 엔지": "OK와 NG",
}


def caption(text):
    for spoken, written in DISPLAY.items():
        text = text.replace(spoken, written)
    measure = font(33).getlength
    if measure(text) <= 1680:
        return text
    words = text.split()
    midpoint = min(range(1, len(words)), key=lambda i: abs(
        measure(" ".join(words[:i])) - measure(" ".join(words[i:]))))
    lines = [" ".join(words[:midpoint]), " ".join(words[midpoint:])]
    if any(measure(line) > 1680 for line in lines):
        raise ValueError(f"Caption too wide: {text}")
    return "\n".join(lines)


def ass_event(start, end, text):
    text = text.replace(chr(10), r'\N')
    return f"Dialogue: 0,{stamp(start, ass=True)},{stamp(end, ass=True)},Caption,,0,0,0,,{text}\n"


def run(args, *, cwd=None):
    subprocess.run([str(x) for x in args], cwd=cwd, check=True)


def speech_cues(chapters, work, silent):
    if silent:
        return {}
    cues = {(chapter["id"], index): work / (
        f"{chapter['id']}-{index}-{sha256(text.encode('utf-8')).hexdigest()[:12]}.wav")
        for chapter in chapters for index, text in enumerate(chapter["cues"])}
    missing = [{"file": str(cues[chapter["id"], index]), "text": text}
               for chapter in chapters for index, text in enumerate(chapter["cues"])
               if not cues[chapter["id"], index].exists()]
    if missing:
        manifest = work / "speech-input.json"
        manifest.write_text(json.dumps(missing, ensure_ascii=False), encoding="utf-8")
        run(["powershell.exe", "-NoProfile", "-File", SCRIPT / "narrate.ps1", "-Manifest", manifest])
    return cues


def duration_of_wave(file):
    with wave.open(str(file), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def cues_for(chapter, duration, waves):
    items = [(caption(text), waves.get((chapter["id"], index)))
             for index, text in enumerate(chapter["cues"])]
    lengths = [duration_of_wave(file) if file else max(2.1, len(text) / 10)
               for text, file in items]
    lead, gap, tail = 0.35, 0.26, 0.35
    delay = max(lead, (duration - tail - sum(lengths) - gap * (len(items) - 1)) / 2)
    tempo = max(1, sum(lengths) / (duration - delay - tail - gap * (len(items) - 1)))
    for (text, file), length in zip(items, lengths, strict=True):
        end = delay + length / tempo
        yield delay, min(end + 0.15, duration), text, file, tempo
        delay = end + gap


def ffmpeg_base(ffmpeg):
    return [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-filter_complex_threads", "2"]


def render(ffmpeg, raw, work, chapter, duration, segment, cues, index):
    target = work / f"part-{index:02}.mp4"
    cover = work / "frame.png"
    local_ass = work / "current.ass"
    local_ass.write_text(ASS_HEADER + "".join(ass_event(a, b, t) for a, b, t, _, _ in cues), encoding="utf-8")
    command = ffmpeg_base(ffmpeg)
    filters = []
    if segment:
        start = segment["recordingFrom"]
        recorded = segment["recordingTo"] - start
        factor = 1 if chapter["id"] == "inference" else min(1.45, duration / recorded)
        if chapter["id"] == "inference" and recorded > duration:
            factor = (duration - 0.3) / recorded
        card(chapter, cover, frame=True, trimmed=factor < 1 and chapter["id"] == "inference")
        command += ["-ss", f"{start:.4f}", "-i", raw / segment["file"], "-loop", "1",
                    "-framerate", str(FPS), "-i", cover]
        filters += [
            f"[0:v]trim=duration={recorded:.4f},setpts={factor:.7f}*(PTS-STARTPTS),fps=30,"
            f"scale=1680:945:flags=lanczos,tpad=stop_mode=clone:stop_duration={duration}[screen]",
            "[1:v][screen]overlay=x=120:y=45,setsar=1,ass=current.ass[v]",
        ]
    else:
        assert chapter["id"] in ("title", "ending")
        card(chapter, cover)
        command += ["-loop", "1", "-framerate", str(FPS), "-i", cover]
        filters += ["[0:v]setsar=1,ass=current.ass[v]"]
    command += ["-filter_complex", ";".join(filters), "-map", "[v]", "-t", duration,
                "-r", FPS, "-c:v", "libx264", "-preset", "veryfast", "-threads", "4",
                "-crf", "17", "-pix_fmt", "yuv420p", target]
    run(command, cwd=work)
    return target


def soundtrack_for(file, version, chapters, waves, ffmpeg, duration):
    rate = 48000
    width = 2
    result = bytearray(duration * rate * width)
    offset = 0
    for chapter in chapters:
        length = chapter[version]
        if not length:
            continue
        for start, end, _, speech, tempo in cues_for(chapter, length, waves):
            with wave.open(str(speech), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, width, rate):
                    raise ValueError(f"Unexpected TTS format in {speech.name}")
                data = audio.readframes(audio.getnframes())
            if tempo > 1:
                data = subprocess.run(
                    ffmpeg_base(ffmpeg) + ["-i", speech, "-af", f"atempo={tempo:.6f}",
                                           "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"],
                    check=True, capture_output=True,
                ).stdout
            if not data or max(map(abs, array("h", data))) < 512:
                raise ValueError(f"Generated narration is silent in {speech.name}")
            begin = round((offset + start) * rate) * width
            stop = begin + min(len(data), round((end - start) * rate) * width)
            result[begin:stop] = data[:stop - begin]
        offset += length
    with wave.open(str(file), "wb") as audio:
        audio.setparams((1, width, rate, 0, "NONE", "not compressed"))
        audio.writeframes(result)



def edit(root, version, chapters, segments, waves, ffmpeg):
    stem = STEMS[version]
    raw = root / "raw-recordings"
    work = root / "editing" / version
    work.mkdir(parents=True, exist_ok=True)
    ffconcat = work / "parts.txt"
    subtitles, ass_events, narration, timeline = [], [], [], []
    offset = 0
    for chapter in chapters:
        duration = chapter[version]
        if not duration:
            continue
        name = chapter["id"]
        segment = segments.get(name)
        if not segment and name not in ("title", "ending"):
            raise ValueError(f"Missing completed recording segment {name}")
        if segment and segment["file"].endswith("-partial.webm"):
            raise ValueError(f"Partial take for {name}")
        print(version, stamp(offset).split(",")[0], name, flush=True)
        cues = list(cues_for(chapter, duration, waves))
        for start, end, text, _, _ in cues:
            subtitles.append(f"{len(subtitles) + 1}\n{stamp(offset + start)} --> {stamp(offset + end)}\n{text}")
            ass_events.append(ass_event(offset + start, offset + end, text))
        narration.append(f"## {stamp(offset).split(',')[0]}–{stamp(offset + duration).split(',')[0]} · {chapter['label']}\n\n"
                         + "\n\n".join(caption(text).replace("\n", " ") for text in chapter["cues"]))
        timeline.append({"id": name, "start": offset, "duration": duration, "source": segment})
        offset += duration
    for index, (entry, chapter) in enumerate(zip(timeline, [row for row in chapters if row[version]], strict=True)):
        duration = entry["duration"]
        cues = list(cues_for(chapter, duration, waves))
        entry["file"] = render(ffmpeg, raw, work, chapter, duration, entry["source"], cues, index).name
    ffconcat.write_text("ffconcat version 1.0\n" + "".join(
        f"file '{entry['file']}'\nduration {entry['duration']}\n" for entry in timeline), encoding="ascii")
    pending = work / "final.mp4"
    command = ffmpeg_base(ffmpeg) + ["-f", "concat", "-safe", "1", "-i", ffconcat]
    if waves:
        soundtrack = work / "soundtrack.wav"
        soundtrack_for(soundtrack, version, chapters, waves, ffmpeg, offset)
        command += ["-i", soundtrack, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-af", "loudnorm=I=-16:TP=-2:LRA=9,aresample=48000",
                    "-c:a", "aac", "-b:a", "160k", "-ac", "1"]
    else:
        command += ["-map", "0:v", "-c:v", "copy"]
    command += ["-map_metadata", "-1", "-t", offset, "-movflags", "+faststart", pending]
    run(command, cwd=work)
    pending.replace(root / "videos" / (stem + ".mp4"))
    (root / "subtitles" / (stem + ".srt")).write_text("\n\n".join(subtitles) + "\n", encoding="utf-8-sig")
    (root / "subtitles" / (stem + ".ass")).write_text(ASS_HEADER + "".join(ass_events), encoding="utf-8")
    filename = "midterm-script-ko.md" if version == "midterm" else "full-demo-script-ko.md"
    (root / "narration" / filename).write_text(
        "# 한국어 내레이션 대본\n\n" + "\n\n".join(narration) + "\n", encoding="utf-8")
    (root / "verification" / (version + "-timeline.json")).write_text(
        json.dumps(timeline, indent=2) + "\n", encoding="utf-8")


def synchronize_recordings(raw, segments, ffprobe):
    groups = {}
    for segment in segments.values():
        groups.setdefault(segment["file"], []).append(segment)
    for file, items in groups.items():
        duration = float(subprocess.check_output(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "format=duration", "-of", "csv=p=0", raw / file], text=True,
        ).strip())
        capture_end = max(item.get("captureEnd", item["to"]) for item in items)
        offset = max(0, capture_end - duration)
        for item in items:
            item["recordingFrom"] = max(0, item["from"] - offset - 0.05)
            item["recordingTo"] = min(duration, item["to"] - offset - 0.2,
                                      item.get("reviewedOut", duration))
            if item["recordingTo"] <= item["recordingFrom"]:
                raise ValueError(f"Invalid calibrated interval in {file}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--version", choices=("midterm", "full", "both"), default="both")
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    for directory in ("videos", "subtitles", "narration", "verification", "editing/speech"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    chapters = json.loads((SCRIPT / "chapters.json").read_text(encoding="utf-8-sig"))
    waves = speech_cues(chapters, root / "editing" / "speech", args.silent)
    segments = {}
    for filename in sorted((root / "raw-recordings").glob("segments-*.json")):
        segments.update(json.loads(filename.read_text(encoding="utf-8")))
    synchronize_recordings(root / "raw-recordings", segments, args.ffprobe)
    for version in STEMS if args.version == "both" else [args.version]:
        edit(root, version, chapters, segments, waves, args.ffmpeg)


if __name__ == "__main__":
    main()
