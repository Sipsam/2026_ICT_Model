# ICT Model V2 Windows CPU 설치

Python 3.11.9 x64와 Windows Python Launcher(`py.exe`)가 필요합니다.
소스에서 프런트엔드를 처음 빌드할 때는 Node.js 24.22.1 이상(24.x)과
npm 11.19.1 이상(11.x)이 필요합니다. 전달 ZIP에는 프런트엔드 빌드와
앱 wheel이 포함되어 있어 Node.js와 npm이 필요 없습니다. Python 3.11.9 x64와
Windows Python Launcher는 별도로 설치해야 합니다. 모델 원격 설치에는 ZIP과
압축 해제본에 약 3.8 GB가 소요됩니다. Python 의존성, 소스 빌드 및
검사 데이터용 여유 공간도 확보합니다.

```powershell
git clone https://github.com/Sipsam/2026_ICT_Model.git
cd 2026_ICT_Model
.\setup.bat
.\start.bat
```

전달 ZIP을 사용하면 위 명령의 처음 두 줄 대신 ZIP을 풀고 해당 디렉터리로
이동합니다. 설치용 터미널에서 `setup.bat`를 실행하고 완료 후 `start.bat`를
실행합니다. PowerShell에서는 `setup.ps1`과 `start.ps1`을 직접 실행할 수도
있습니다. 브라우저 주소는 **http://127.0.0.1:8000/** 입니다.
CPU 모델 준비에 수 분이 걸릴 수 있습니다. 콘솔에 HTTP 준비 메시지가
표시된 후 접속합니다. 실행 콘솔에서 Ctrl+C로 종료합니다.

기존 Step 17 전달 ZIP과 PDF 매뉴얼의 `refactor/image-only-v2` 지정 명령도
당시 개발 브랜치를 받는 대체 경로로 사용할 수 있습니다. 일반 설치는 위의
기본 브랜치 Clone 명령을 사용합니다.

## Step 22 소스 설치의 로그인

Step 22 기능을 포함한 브랜치에서는 설치 후 서버를 시작하기 전에 초기 관리자를
생성합니다. 승인된 배포 브랜치 또는 Step 22 기능 브랜치의 소스를 사용할 때
적용합니다. 기존 Step 17 배포 ZIP은 기존 실행 절차를 따릅니다.

```powershell
.\.ict-venv\Scripts\ict.exe app auth bootstrap-admin --app-root "$env:LOCALAPPDATA\ICT\PoC\application" --username ict-admin --display-name "ICT Administrator"
```

사용자 지정 AppRoot를 사용했다면 동일한 경로를 지정합니다. 터미널에서
숨김 입력으로 새 비밀번호를 설정합니다. 시작한 뒤 브라우저에서 로그인하거나
회원가입을 신청할 수 있습니다. [계정과 권한](../authentication.md)

## 모델 획득과 데이터 위치

기본 설치는 이미 설치된 모델을 검증해 재사용합니다. 소스의
`dist/ict-model-p0-v1.0.0.zip`이 있으면 해당 ZIP을 검증합니다.
원격 획득 시 GitHub Releases를 우선 사용하고 연결·권한·서비스 오류 시
Google Drive를 시도합니다. 두 공급자의 기존 업로드는 동일한 1,883,503,273
바이트 ZIP으로 고정되어 있습니다. 크기, SHA-256, Bundle ID를 확인한
뒤 설치합니다. 무결성 불일치는 설치 실패로 처리합니다.

- [GitHub Releases 모델 ZIP](https://github.com/Sipsam/2026_ICT_Model/releases/download/portable-model-bundle-v1.0.0/ict-model-p0-v1.0.0.zip)
- [Google Drive 모델 ZIP](https://drive.google.com/file/d/1z_Lz9q4qxJdMl5jOqSLtJPbffKMxSsQT/view?usp=sharing)

```powershell
.\setup.bat -LocalArchive 'D:/Downloads/ict-model-p0-v1.0.0.zip'
.\setup.bat -Provider drive
.\setup.bat -AppRoot 'D:/ICT/업무 기록' -ModelWorkspace 'D:/ICT/모델'
.\start.bat -Port 8010 -NoBrowser
```

로컬 ZIP을 명시하면 해당 파일을 검증합니다. 원격 공급자 지정은 신규
획득에 적용됩니다. 기본 저장 위치는 `%LOCALAPPDATA%\ICT\PoC` 아래의
`models`와 `application`입니다. SQLite 파일은
`application/db/inspection.sqlite3`, 관리 대상 업로드는
`application/images`에 저장됩니다. 재실행 시 같은 앱 루트를 사용합니다.
설정은 설치 폴더의 `.ict-install.json`에 저장됩니다. 설치 시
`-ModelWorkspace`의 우선순위가 가장 높고, 그 다음은 `ICT_WORKSPACE`,
저장된 경로, 기본 경로 순서입니다.

## 오류 확인

- 다운로드 중단 시 설치를 다시 실행합니다. 공급자가 지정 범위를 지원하면
  기존 부분 파일에서 재개합니다. 원격 경로가 모두 실패하면 위 링크에서
  수동으로 받은 ZIP을 `-LocalArchive`로 지정합니다.
- 모델 초기화가 계속 실패하면 콘솔의 오류, `/ready`, `/api/v1/system`을
  확인하고 설치 환경이 Windows CPU 버전과 일치하는지 확인합니다.
- 포트가 사용 중이면 기존 실행을 종료하거나 `start.bat -Port 8010`처럼
  사용 가능한 포트로 실행합니다.
- 마이그레이션 오류가 나면 기존 앱 루트를 보존하고 오류 메시지와
  `.ict-venv/Scripts/ict.exe app db status --app-root <절대경로>` 결과를 확인합니다.

첫 설치에는 ZIP에 포함되지 않은 Python 의존성을 받아야 합니다. 로컬 모델 ZIP은 모델 다운로드를
대체합니다. 설치 완료 후 앱과 모델은 루프백 서버에서 실행합니다. 한 프로세스에
정적 화면, 모델 API와 업무 API가 포함됩니다.

P0는 연구 및 PoC용입니다. 생산 사용 적격성과 가중치 재배포 권한은
검증되지 않았고 독립 Final Test도 완료되지 않았습니다. 기존 모델
파일의 링크는 해당 업로드의 획득 경로입니다. [라이선스 및 데이터 사용 조건](../licenses.md)
