"""Create native-resolution crops and slide-ready PNG diagrams."""

import argparse
from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont

CROPS = {
    "dashboard": ("03-dashboard", (219, 19, 1900, 908)),
    "actual-pcb-result": ("06-inspection-result", (219, 19, 1900, 1020)),
    "roi-evidence": ("07b-roi-scores", (230, 0, 1226, 1080)),
    "human-final-judgment": ("09-review-history", (221, 694, 1900, 1061)),
    "xlsx-mapping": ("10-data-import-mapping", (221, 446, 1900, 1079)),
    "analytics": ("13-analytics", (221, 19, 1900, 1079)),
    "analytics-distribution": ("13b-analytics-distribution", (221, 106, 1900, 1079)),
    "filtered-export": ("15-export", (221, 19, 1900, 735)),
}
NAVY = "#101F35"
BLUE = "#1D4ED8"
LIGHT = "#F5F7FA"
LINE = "#C6D4E6"
MUTED = "#4D627B"

DIAGRAMS = {
    "ai-architecture": (
        "AI 검사 구조",
        "고정 P0 · PCB 원본 좌표의 검사 영역별 근거를 결합",
        [
            (60, 340, 255, 490, "PCB 사진", "검사 원본"),
            (310, 340, 575, 490, "RF-DETR Large 512", "원본 좌표의 ROI 탐지"),
            (640, 235, 945, 385, "ConvNeXt V2-Tiny", "정상·대표 불량 분류"),
            (640, 440, 945, 590, "Sharded PatchCore", "정상 패턴 대비 이상 근거"),
            (1010, 340, 1265, 490, "고정 P0 정책", "보정 점수와 근거 결합"),
            (1320, 340, 1540, 490, "AI 판정·근거", "검사별 보존"),
        ],
        [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (4, 5)],
        "분류 점수와 이상 점수는 서로 다른 척도입니다. 일반 이미지의 정상 자동 확정은 제한됩니다.",
    ),
    "hitl-workflow": (
        "검사와 담당자 최종판정",
        "업무를 계정별로 구분하고 기존 AI 판정 근거를 보존",
        [
            (60, 340, 325, 490, "검사담당자", "제품·공정 선택 및 등록"),
            (365, 340, 630, 490, "P0 추론", "검사 영역, 판정 및 근거"),
            (670, 340, 935, 490, "품질담당자", "원본과 검사 근거 검토"),
            (975, 340, 1240, 490, "최종판정 저장", "정상·불량 및 검토 메모"),
            (1280, 340, 1540, 490, "업무 이력", "검토자·시각·리비전"),
        ],
        [(0, 1), (1, 2), (2, 3), (3, 4)],
        "시연에서는 AI가 재검토 필요를 반환했고, 품질담당자가 위치이탈을 최종 기록했습니다.",
    ),
    "system-architecture": (
        "서비스 실행 구조",
        "v0.2.0 Linux 공개 HTTPS 배포와 Windows 격리 시연",
        [
            (60, 340, 265, 490, "브라우저", "사용자별 세션"),
            (315, 340, 520, 490, "HTTPS Caddy", "공개 배포 경로"),
            (570, 340, 850, 490, "FastAPI · React", "인증 및 역할 검증"),
            (920, 235, 1200, 385, "SQLite · 원본 파일", "검사·검토·감사 이력"),
            (920, 440, 1200, 590, "CPU 추론 워커", "고정 P0 번들"),
            (1260, 235, 1540, 385, "데이터 출력", "CSV / XLSX"),
        ],
        [(0, 1), (1, 2), (2, 3), (2, 4), (3, 5)],
        "Windows 녹화는 루프백과 전용 AppRoot에서 수행했습니다. 공개 HTTPS는 별도로 확인했습니다.",
    ),
}


def font(size, bold=False):
    path = "C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf"
    return ImageFont.truetype(path, size)


def diagram(data, destination):
    title, subtitle, nodes, edges, foot = data
    image = Image.new("RGB", (1600, 900), LIGHT)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1600, 172), fill=NAVY)
    draw.text((60, 35), title, fill="white", font=font(51, True))
    draw.text((60, 112), subtitle, fill="#C8DBFF", font=font(24))
    for a, b in edges:
        x1, y1, x2, y2 = nodes[a][:4]
        x3, y3, _, y4 = nodes[b][:4]
        start, end = (x2, (y1+y2)//2), (x3, (y3+y4)//2)
        lane = (x2 + x3) // 2
        draw.line((start, (lane, start[1]), (lane, end[1]), end), fill=BLUE, width=4)
        draw.polygon((end, (x3-12, end[1]-6), (x3-12, end[1]+6)), fill=BLUE)
    for x0, y0, x1, y1, title, label in nodes:
        draw.rounded_rectangle((x0,y0,x1,y1), radius=14, fill="white", outline=LINE, width=2)
        draw.text(((x0+x1)/2, y0+51), title, anchor="mm", font=font(24, True), fill=NAVY)
        draw.text(((x0+x1)/2, y0+98), label, anchor="mm", font=font(19), fill=MUTED)
    draw.line((60, 717, 1540, 717), fill=LINE, width=2)
    draw.text((60, 748), foot, fill=MUTED, font=font(25))
    draw.text((60, 818), "비상  ·  과제 2  ·  ICT Inspection Application v0.2.0", fill=BLUE, font=font(20, True))
    image.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--step23-release", required=True, type=Path)
    args = parser.parse_args()
    sources = args.root / "screenshots/originals"
    crops = args.root / "screenshots/presentation"
    evidence = args.root / "presentation-evidence"
    for path in (crops, evidence):
        path.mkdir(parents=True, exist_ok=True)
    for name, (source, box) in CROPS.items():
        with Image.open(sources / (source + ".png")) as image:
            if image.size != (1920, 1080):
                raise ValueError(f"Unexpected source dimensions for {source}")
            image.crop(box).save(crops / (name + ".png"))
    for name, data in DIAGRAMS.items():
        diagram(data, evidence / (name + ".png"))
    for name in ("benchmark.pdf", "requirement-acceptance.md"):
        shutil.copyfile(args.step23_release / name, evidence / name)


if __name__ == "__main__":
    main()
