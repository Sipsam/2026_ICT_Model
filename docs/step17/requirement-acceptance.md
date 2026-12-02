# 과제 2 최종 인수표

> Historical v0.1.0 acceptance evidence. See the [v0.2.0 Task 2 acceptance record](../requirement-acceptance.md) for the current application.

기준은 「특화산업연계 수요기반 참가기업 모집.pdf」 11·12쪽이다. PDF
지문은 `a7a0254a95e8ce2c920bf4cdab2391ae3ed2b3b9cb1fdeed512e8de3a275e8cd`다.
시안의 화면 구성은 비교 기준이며 예시 수치는 검사 데이터에 사용하지 않았다.
12쪽은 실행 패키지를 요구한다. 제출 형태는 Windows 설치·실행 스크립트,
Python wheel 및 React 빌드다.

## 애플리케이션 기능

| 요구사항 | 구현 기능과 화면·API | 검증 방법 및 결과 | 근거 및 제한 |
| --- | --- | --- | --- |
| 대표 제품·공정과 불량 3–5종 | PCB SMT, 5종. **설정**, **불량 유형 관리**, `/api/v1/products`, `/api/v1/processes`, `/api/v1/defect-types` | **Passed**. 격리 DB에서 제품·공정 등록, 분류 체계 조회 | Windows Edge 합성 워크플로. 생산품 표준과 별도 |
| 이미지 단건·배치와 처리 상태 | **검사 관리**, `/api/v1/inspection-submissions` | **Passed**. 브라우저 새로고침과 상태 복원, 배치의 성공·실패, 중단 작업 복구 | 결정적 예측기와 합성 이미지, 실제 SQLite |
| 전처리·ROI 및 이미지 기반 판정 | **검사 상세**, `/v1/predictions`, `/api/v1/inspections/{id}` | **Passed**. 합성 원본·ROI 표시와 EXIF 좌표 일치 | 실제 모델은 별도 실행 기록에 구분 |
| 원본, 유형, 점수와 사람 최종 판정 | **검사 상세**, `/api/v1/inspections/{id}/reviews` | **Passed**. 상태와 원본 조회, 수정·버전 충돌·리비전 저장, 최초 AI 근거 동일성 | 합성 업무 흐름 검증. 신뢰도는 해당 모델 근거 |
| CSV·Excel 및 공통 데이터 항목 매핑 | **데이터 가져오기**, `/api/v1/imports` | **Passed**. CSV/XLSX, 시트, 열 및 값 매핑, 행 검증, 확정, 중복 방지 | 두 파일 형식을 실제 브라우저에서 처리 |
| 대시보드·반복 현황·검사 이력 | **대시보드**, **검사 결과**, **통계 분석**, **모델 관리** | **Passed**. 집계·분포·이력·필터·커서, 직접 경로와 새로고침 | 실서버 집계와 합성 응답으로 경계 조건 확인 |
| 제품·기간·유형별 조회와 Excel 출력 | **검사 결과**, **데이터 관리**, `/api/v1/exports` | **Passed**. 조건을 바꿔 CSV와 XLSX를 다운로드하고 데이터를 대조 | 합성 앱 기록에 대한 기능 결과 |
| 협력사 기록과 이미지 검사 통합 실행 | `setup.bat`, `start.bat`, 정적 React 및 FastAPI, `/health`, `/ready`, `/api/v1/system` | **Passed**. 격리 Windows 설정, 정확한 런타임, 정적 빌드, SQLite 초기화. 런처 실행 증거는 아래 기록 참조 | 단일 사용자 루프백. 스크립트 기반이며 독립 EXE는 미생성 |
| 현장 실무자 운영·PoC 매뉴얼 | 한국어 매뉴얼 PDF 및 수정 가능한 HTML | **Passed**. A4 5쪽, 한글 텍스트 추출·페이지 배치 확인 | 합성 브라우저 화면 표시 |

## 모델 연구 검증

| 요구사항 | 구현 및 근거 | 검증 결과와 한계 |
| --- | --- | --- |
| 공개·기존 데이터 개발과 3종 이상 비교 | AI Hub 71900 v1.1, 공통 개발 프로토콜, 19개 Pilot, 12개 Full/Expanded Fit, 24개 조합 | **Passed**. 보존 집계·프로토콜 기록과 대조. Selection과 Policy는 개발 역할이며 Verified Normal은 0 |
| MVP 모델 선정 및 비교 보고서 | RF-DETR Large 512 + ConvNeXt V2-Tiny + Sharded PatchCore의 고정 P0, 한국어 벤치마크 PDF·HTML | **Passed**. A4 4쪽 및 표·그래프·한글 확인. 외부 SolDef_AI·Ülger·PCBSPDefect 진단 한계 포함 |
| 기존 모델·데이터 계약 보존 | [기본 배포 Manifest](https://github.com/Sipsam/2026_ICT_Model/blob/c2206a91fb42641b9a0589b21905a6ed1c4888b7/src/ict_pipeline/inspection/default-bundle.json), Step 12 Portable 계약 | ZIP 원본·GitHub·Drive 모두 SHA-256 `7bd09665bafe0bf4b274f9c56f1b6ff6ceca25724516ae77b9a7e32b3cc1752d`. 신규 학습·보정·운영 정책 변경 범위 제외 |

## 생산 배포 자격

**Not run.** 생산 검증, 독립 Tier A Final Test, 보호된 Historical Test,
상업적 사용 및 가중치 재배포 적격성은 별도 범위다.
`research_only=true`, `deployment_eligible=false`, `redistribution_verified=false`를
유지한다. 기존 외부 진단 결과는 독립 생산 검증의 근거로 사용하지 않는다.

## Step 17 실행 기록

- **Passed** · GitHub Release `portable-model-bundle-v1.0.0` ID 465617461,
  asset ID 819773115, `uploaded`, `draft=false`, `prerelease=false`.
  메타데이터와 실제 수신 ZIP 모두 1,883,503,273바이트 및 고정 digest를 확인했다.
  최초 스트림의 부분 파일에 중복 없는 HTTP 206 범위를 이어 붙였다.
  [GitHub Release](https://github.com/Sipsam/2026_ICT_Model/releases/tag/portable-model-bundle-v1.0.0)
- **Passed** · Drive 파일 `1z_Lz9q4qxJdMl5jOqSLtJPbffKMxSsQT`의
  이름 `ict-model-p0-v1.0.0.zip`, `shared=true`, `anyone/reader`.
  확인 URL에서 익명으로 전체 파일을 받았고 GitHub ZIP과 정확한 크기·SHA-256이
  일치했다. [Google Drive](https://drive.google.com/file/d/1z_Lz9q4qxJdMl5jOqSLtJPbffKMxSsQT/view?usp=sharing)
- **Passed** · 브라우저 합성 통합 시험 10개. 빈 업무 DB 전용 및 실제 CPU 전용
  두 케이스는 해당 합성 모드에서 건너뛰었다. Vitest 10개 통과.
- **Passed** · 집중 Python 회귀 55개. Windows 링크 권한 제한으로 1개 건너뜀.
  변경 파일 Ruff 및 Python 컴파일 통과. 저장소 전체 Ruff는 기준선과 동일한
  49개 기존 오류를 보고했다.
- **Passed** · 지정 브랜치 원격 Clone에 Step 17 소스 변경을 적용한 격리 Windows
  체크아웃에서 새 `.ict-venv`를 생성하고 124개 핀에 맞춰 설치했다. `pip check`,
  CPU 런타임과 NMS·ROI Align 연산 확인, `npm ci` 및 TypeScript/Vite 빌드,
  SQLite `0001_inspection` 초기화가 통과했다. 체크아웃 경로에는 공백과 한글이 있었고
  개발용 가상환경, 프런트엔드 빌드, DB 또는 학습 데이터에 의존하지 않았다.
  의존성 다운로드 캐시는 재사용했다.
- **Passed** · GitHub 수신본은 영수증과 함께 격리 Workspace의 SHA-256 캐시에
  넣고 기본 공급자 흐름으로 설치했다. Drive에서 받은 로컬 ZIP은
  `-LocalArchive`를 지정해 별도 Workspace에 설치했다. 두 경우의 Portable Bundle ID는
  `88cc2baf462b17acc94a4d1d394c2317b107d18b12a2dcd21c194ab5a2c8a613`이다.
  네트워크 실패 시 대체 공급자로 전환하고 무결성 실패 시 중단하는 동작은
  모의 응답 테스트로 검증했다.
- **Passed** · 설정 재실행 시 Python 패키지 설치, 모델 다운로드 및 Vite
  재빌드가 필요하지 않았다. 기존 모델과 프런트엔드를 검증해 재사용하고 DB
  revision을 유지했다. 같은 디렉터리의 동시 설정 잠금과 점유 포트에 대한 런처
  거부를 별도로 확인했다. 점유 포트의 기존 서버는 계속 준비 상태였다.
- **Passed** · 최종 `start.bat`에서 단일 FastAPI/Uvicorn 리스너를 확인했다.
  모델 검증·초기화 123.19초 후 `/ready`가 위 Portable Bundle을 반환했고,
  `/v1/models`에서 RF-DETR, ConvNeXt V2-Tiny, PatchCore를 확인했다.
  `/health`, `/api/v1/system`, 제출 및 대시보드가 CPU 추론 중과 완료 후
  모두 HTTP 200을 반환했다.
- **Passed** · 보존된 개발 PCB 이미지 1장의 CPU 추론은 47.436초, 결과
  `defective`, 실행 `complete`, 원본 ROI 2개였다. 담당자 검토 리비전 1과
  최초 AI 근거 동일성, 대시보드·이력, 필터를 적용한 CSV/XLSX를 브라우저에서
  확인했다. 앱 Python 프로세스의 루프백 외 소켓 접근과 연구 Workspace 접근을
  감사 훅으로 차단하고 별도 가중치 캐시로 실행했다. 이 확인은 Windows 네트워크
  어댑터를 물리적으로 차단한 시험과 검증 범위가 다르다.
- **Passed** · 첫 Uvicorn 프로세스의 정상 종료를 확인했다. 같은 앱 루트에서
  새 프로세스가 50.21초에 모델을 준비했으며 저장된 단일 검사, 검토 리비전,
  원본 ROI, 대시보드와 SPA 직접 접근을 Edge에서 다시 확인했다. 재시작한
  실제 런처에서도 합성 CSV/XLSX의 매핑, 검증, 확정, 커서 및 엑셀 출력 시험을 통과했다.
- **Passed** · 원본 Research Bundle의 독립 Pin
  `bf5e7287fb40d9dde5bb9e79e632f84a1009be50ad09469af6bb0cf94b2d747d`로
  `ict bundle verify`를 다시 실행했다. 설치한 Portable Bundle 및 원래 로컬 ZIP과
  함께 고정 식별자를 보존했다.
- **Passed** · 새 환경 CLI 도움말, npm 의존성 검사, ESLint와 OpenAPI
  변경 감지. 문서 9쪽의 한글 텍스트 추출과 렌더링을 확인했다.
- **Not run** · 전체 선택 Python 회귀는 CPU 실모델 검증과의 메모리 경쟁을
  줄이기 위해 중단했다. 위 집중 Python 회귀는 완료했다.
  이번 릴리스의 Linux/CUDA 재검증 및 독립 EXE 빌드는 수행 범위에서 제외했다.

## 전달 파일

`dist/step17/`에 설치·실행 ZIP, 새 Python wheel, 한국어 벤치마크 PDF,
5쪽 PoC 매뉴얼 PDF, 편집 원본 ZIP 및 본 인수표를 배치했다. 파일 크기와
지문은 `release-inventory.json`과 `SHA256SUMS.txt`에 있다. 애플리케이션
소스는 `refactor/image-only-v2` 브랜치에서 받고, ZIP 모델 버전은
`portable-model-bundle-v1.0.0`에서 받는다.
[설치 안내](https://github.com/Sipsam/2026_ICT_Model/blob/c2206a91fb42641b9a0589b21905a6ed1c4888b7/docs/step17/installation.md)

**Passed** · 실행 ZIP의 28개 파일과 편집 원본 ZIP의 7개 파일을 각각
내부 SHA-256 목록 및 ZIP CRC와 대조했다. 새 wheel의 Python 소스 및
패키지 리소스는 빌드 체크아웃과 일치한다. 앱 ZIP에는 프런트엔드 Vite
manifest와 해시 자산, wheel 안의 기본 모델 Manifest와 Alembic migration,
런처와 매뉴얼이 들어 있다. 모델 ZIP, 학습 데이터, 검사 DB, 로컬 환경 파일은
패키지 목록에서 제외했다.

**Passed** · 패키지를 공백과 한글이 있는 별도 폴더에 풀고 Node.js와
npm 경로를 제거했다. 잠긴 의존성과 검증된 모델을 재사용하면서 새 가상환경에
wheel을 설치하고 새 DB를 초기화했다. 패키지의 사전 빌드 프런트엔드를
재사용해 루프백 `/ready` 및 SPA 직접 경로를 검증했다.
