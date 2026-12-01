# ICT Pipeline 문서

- [V2 integrated visual inspection](models.md#v2-integrated-visual-inspection)
- [V2 pretrained assets and Pilot profiles](models.md#step-70-official-assets-and-pilot-profiles) · [CPU and Linux CUDA setup](runtime.md#v2-step-70-cpu-and-linux-cuda-setup)
- [V2 Step 7.2 multi-model pilot](gpu-training-pilot.md#v2-step-72-multi-model-pilot)
- [V2 Step 7.3 nine-model training](gpu-training-pilot.md#v2-step-73-nine-model-training)
- [V2 Step 7.3 multi-scale comparison](gpu-training-pilot.md#step-73-multi-scale-comparison)
- [V2 Step 7.3 YOLO26 and DINOv3 follow-up](gpu-training-pilot.md#step-73-yolo26-and-dinov3-follow-up)
- [V2 verified bundles and REST API](rest-api.md#v2-visual-inspection-api)
- [V2 End-to-End Composition Evaluation](models.md#v2-end-to-end-composition-evaluation)
- [V2 Step 8 PCB composition results](gpu-training-pilot.md#step-8-detector-generated-roi-selection)
- [V2 Step 8.1 inspection error and policy diagnostics](gpu-training-pilot.md#step-81-inspection-error-and-policy-diagnostics)
- [V2 Step 9 external generalization and research evaluation](gpu-training-pilot.md#v2-step-9-external-generalization)
- [V2 독립 평가, 보정, 운영 임계값](models.md#v2-independent-evaluation-and-calibration)

- [V2 ROI 이상 탐지 학습·체크포인트·추론](models.md#v2-anomaly-detection-training)
- [V2 Object Detection 학습·체크포인트·추론](models.md#v2-object-detection-training)

- V2 Architecture D · [Prepared Dataset](data-access.md#architecture-d-prepared-dataset) · [Model candidates](models.md#architecture-d-candidates)
- [V2 이미지 데이터 감사와 revision 게시](data-access.md#v2-image-only-revisions)
- [V2 ROI 분류 학습·체크포인트·추론](models.md#v2-roi-classification-training)

## 최종 연구와 유지보수

- [최종 연구 보고서와 집계 그림](final-report.md)
- [저장소 점검과 스크립트 역할](maintenance-audit.md)
- [산출물 및 테스트 저장소 관리](artifact-management.md)
- [라이선스 및 데이터 사용](licenses.md)

## 데이터, 학습 및 평가

- [AI Hub 데이터 취득](data-access.md) · [누출 검사, 분할 발행 및 Test 절차](dataset-integrity.md)
- [Group 검증과 detector 조기 확정](group-retraining.md) · [Faster R-CNN, YOLO, RT-DETR](models.md)
- [멀티모달 데이터](multimodal-data.md) · [모델 구조](multimodal-architecture.md) · [학습 프로필과 체크포인트](multimodal-training.md)
- [센서 분석과 ablation](multimodal-analysis.md) · [멀티모달 추론 및 평가](multimodal-inference.md)
- [학습 최적화](training-optimization.md) · [GPU pilot](gpu-training-pilot.md) · [실데이터 smoke test](real-data-smoke-test.md)

## 실행과 검사 인터페이스

- [Windows, Linux, WSL2, macOS](platforms.md) · [실행 환경](runtime.md) · [문제 해결](troubleshooting.md)
- [검사 CLI와 결과 계약](inspection-interface.md) · [REST API](rest-api.md) · [스트리밍](input-streaming.md)
- [SQLite 이력](inspection-database.md) · [대시보드](inspection-dashboard.md) · [합성 서비스 통합 검증](inspection-e2e.md)
- [Faster R-CNN 외부 이미지 후보 진단](detector-external-diagnosis.md)
- [외부 PCB COCO 라벨 템플릿](examples/domain-generalization/instances_external.json)
- [Faster R-CNN 독립 도메인 일반화 벤치마크](detector-external-diagnosis.md)

## 이전 검증 기록

- [초기 통합 및 신뢰성 점검](integration-audit.md)
- [학습 전 준비 상태](pretraining-readiness.md)
