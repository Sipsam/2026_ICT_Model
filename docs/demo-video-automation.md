# v0.2.0 한국어 시연 영상 재현

[과제 2 시연 절차](step23-demo.md)와 [과제 인수](requirement-acceptance.md)를 기준으로
Windows에서 실제 브라우저 업무를 녹화합니다. 제출 편집본은 175초, 상세 편집본은 267초를
기준으로 제작하고 최종 시간은 FFprobe로 확인합니다.

## 입력과 실행 범위

- [Windows CPU 설치](step17/installation.md)를 완료한 v0.2.0 실행 패키지와 기존 P0
  번들을 사용합니다. 애플리케이션과 모델 가중치는 설치본에서 읽고, DB와 계정은 새 경로에
  생성합니다. 패키지 기준 커밋은 07b7c74754bf078aca9e7fd85c3958b9dbaa2f65입니다.
- Step 23의 `ict-demo-synthetic.zip`에서 CSV와 XLSX를 읽습니다. CSV 10행을 실제
  가져오기 API로 준비하고 XLSX 10행을 브라우저에서 매핑·검증·확정합니다. 대시보드 기본
  기간에 속하는 합성 날짜가 필요하면 기존 `scripts/prepare_demo_records.py`로
  촬영 시점에 맞춘 합성 파일을 생성한 뒤 같은 이름으로 ZIP에 담습니다.
- 이미지 입력은 Fontana, Calabrese, Agnusdei, Papadia, Del Prete (2024)의
  *SolDef_AI* 논문 Fig. 5 오른쪽 사진을 자른 JPEG입니다. 그림의 출처와 자른 영역
  사용을 영상 끝과 제출 증거에 명시합니다. 이 단일 실행은 UI·업무 시연입니다.
  [원문과 그림](https://doi.org/10.3390/jmmp8030117) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- 공개 HTTPS에서는 익명 GET으로 로그인 화면, `/ready` 및 보호 요청의 401을 확인합니다.
  인증, 계정 등록, 기록 저장은 Windows 루프백에서 실행합니다.

## 녹화와 편집

실행 패키지의 Python 환경에는 Pillow와 openpyxl이 있어야 합니다. Node.js,
Microsoft Edge, FFmpeg/FFprobe의 libass 지원과 맑은 고딕이 필요합니다.
한국어 음성은 Windows `Microsoft Heami Desktop`을 사용합니다. 음성을 제공하지 않는
Windows 환경에서는 `edit.py`와 `verify.py`에 각각 `--silent`를 전달할 수 있습니다.
Playwright는 기존 프런트엔드의 `npm ci` 환경을 사용하며 Playwright용 FFmpeg가 필요합니다.

다음 PowerShell 예에서 패키지·소스·산출물 경로를 실제 설치에 맞춥니다.
첫 콘솔의 서버 준비 메시지를 확인한 뒤 두 번째 콘솔에서 녹화합니다.

~~~powershell
$env:ICT_DEMO_OUT = 'D:/demo-output'
$env:ICT_DEMO_PACKAGE = 'D:/installed-v0.2.0'
$env:ICT_DEMO_RELEASE = 'D:/release-v0.2.0'
$env:ICT_PLAYWRIGHT = (Resolve-Path 'frontend/node_modules/playwright').Path
$env:ICT_DEMO_AUTOMATION = (Resolve-Path 'scripts/demo_video').Path

$py = Join-Path $env:ICT_DEMO_PACKAGE '.ict-venv/Scripts/python.exe'
$out = $env:ICT_DEMO_OUT
$automation = $env:ICT_DEMO_AUTOMATION
New-Item -ItemType Directory -Force "$out/inputs" | Out-Null
node frontend/node_modules/playwright/cli.js install ffmpeg
curl.exe -fLsS 'https://mdpi-res.com/jmmp/jmmp-08-00117/article_deploy/html/images/jmmp-08-00117-g005.png' -o "$out/inputs/figure5.png"
& $py "$automation/prepare_sample.py" "$out/inputs/figure5.png" "$out/inputs/soldef-figure5-right.jpg"

# 콘솔 1
& $py "$automation/launch.py" --package $env:ICT_DEMO_PACKAGE --fixtures "$env:ICT_DEMO_RELEASE/ict-demo-synthetic.zip" --session "$out/session"

# 같은 변수 설정을 적용한 콘솔 2
node "$automation/record.cjs" $out "$out/session" "$out/inputs/soldef-figure5-right.jpg"
# 녹화가 끝나면 콘솔 1에서 Ctrl+C로 종료합니다.
& $py "$automation/edit.py" $out
& $py "$automation/presentation.py" $out --step23-release $env:ICT_DEMO_RELEASE
& $py "$automation/verify.py" $out --session "$out/session"
~~~

`record.cjs`의 마지막 선택 인자는 쉼표로 구분한 단계입니다. 순서는
`accounts,inspection,review,imports,reporting,public`입니다. `reporting,public`은 기존 시연
상태에서 재촬영할 수 있습니다. 가입·검토·가져오기 등의 변경을 다시 녹화할 때는 전용
신규 세션에서 실행합니다. 종료한 세션은 동일 포트에서 `launch.py --resume`으로 다시 열
수 있습니다. 이미 사용 중인 포트는 시작 전에 검사합니다.

`raw-recordings`의 WebM과 `segments-*.json`을 함께 보존합니다. 편집기는 마커에서 실제
UI 구간을 추출하고, 짧은 장면 끝은 읽을 수 있도록 유지합니다. 추론 장면은 원래 속도를
우선하며 약정 길이 초과로 대기를 압축할 때만 화면에 표시합니다. `chapters.json`에서
두 편집본의 타이밍과 내레이션을 편집할 수 있습니다. 시각 확인으로 특정 영상의 구간 끝을 좁힐 때는 구간 마커에 WebM 기준 초 단위의 reviewedOut을 기록합니다. 자막을 내장한 MP4, SRT/ASS,
대본을 함께 저장합니다.

검증은 코덱·해상도·러닝타임·faststart, 전체 디코딩, 비정상 검은 프레임, 오디오 레벨,
자막 타이밍·줄 수, 고해상도 PNG, XLSX 내용, SQLite, 시연 비밀번호의 바이트 노출을
확인합니다. 영상에서 추출한 대표 프레임으로 챕터와 화면 내용을 직접 확인합니다.
결과 보고서를 추가한 뒤 `verify.py --checksums-only`로 산출물 체크섬을 갱신합니다.
`session`, `editing`, 브라우저 녹화, 최종 파일 및 가중치는 저장소 밖에 유지합니다.
시연 계정 비밀번호를 담는 `session/local-credentials.json`은 실행 사용자에게만
접근 권한을 부여한 뒤 작성합니다. 이 파일은 영상 배포 목록에 포함하지 않습니다.
