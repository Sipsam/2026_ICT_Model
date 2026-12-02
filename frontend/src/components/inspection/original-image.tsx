import { useState } from 'react'
import { z } from 'zod'
import { type Schema } from '../../lib/api'
import { defects, EmptyState, ScoreDisplay } from '../common/presentation'
import { Button } from '../ui/primitives'
import { decisionExplanations } from './decision-explanations'

const xyxy = z.tuple([z.number(), z.number(), z.number(), z.number()])
const geometry = z.object({
  roi_id: z.string(),
  original_size: z.tuple([z.int().positive(), z.int().positive()]),
  original_box: xyxy,
  crop_bounds: z.tuple([z.int(), z.int(), z.int(), z.int()]),
})

export function boxRect([x, y, right, bottom]: z.infer<typeof xyxy>) {
  return { x, y, width: right - x, height: bottom - y }
}

function defectName(value: unknown) {
  return typeof value === 'string' && Object.hasOwn(defects, value)
    ? defects[value as keyof typeof defects]
    : null
}

export function OriginalImageOverlay({
  src,
  alt,
  width,
  height,
  objects,
  compact = false,
}: {
  src?: string
  alt: string
  width?: number
  height?: number
  objects: NonNullable<Schema['InspectionDetail']['ai_evidence']>['objects']
  compact?: boolean
}) {
  const [failedSrc, setFailedSrc] = useState<string>()
  const [loadedSrc, setLoadedSrc] = useState<string>()
  const [active, setActive] = useState<string>()
  const regions = objects.flatMap((object, index) => {
    const parsed = geometry.safeParse(object.roi)
    if (!parsed.success) return []
    const roi = parsed.data
    const box = boxRect(roi.original_box)
    const crop = boxRect(roi.crop_bounds)
    if (
      roi.original_size[0] !== width ||
      roi.original_size[1] !== height ||
      box.width <= 0 ||
      box.height <= 0 ||
      crop.width <= 0 ||
      crop.height <= 0 ||
      crop.x < 0 ||
      crop.y < 0 ||
      crop.x + crop.width > width ||
      crop.y + crop.height > height
    )
      return []
    return [{ id: roi.roi_id, box, crop, label: `영역 ${index + 1}`, object }]
  })

  return (
    <>
      {src && width && height && src !== failedSrc ? (
        <div
          className={`roi-frame${compact ? ' roi-compact' : ''}`}
          style={{ aspectRatio: width / height }}
        >
          {!compact && loadedSrc !== src && (
            <span className="roi-loading" role="status">
              이미지 불러오는 중
            </span>
          )}
          <img
            src={src}
            width={width}
            height={height}
            alt={alt}
            onLoad={() => setLoadedSrc(src)}
            onError={() => setFailedSrc(src)}
          />
          {loadedSrc === src && regions.length > 0 && (
            <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
              {regions.map(({ id, box, crop }, index) => (
                <g key={id} data-active={id === active}>
                  {id === active && (
                    <rect {...crop} className="crop-box" vectorEffect="non-scaling-stroke" />
                  )}
                  <rect
                    {...box}
                    className="roi-box"
                    vectorEffect="non-scaling-stroke"
                    onPointerDown={() => setActive(id)}
                  />
                  <text x={Math.max(box.x, 0)} y={Math.max(box.y, height / 18)} fontSize={height / 22}>
                    {index + 1}
                  </text>
                </g>
              ))}
            </svg>
          )}
        </div>
      ) : (
        <EmptyState
          message={
            src && src === failedSrc ? '원본 이미지를 불러오지 못했습니다.' : '원본 이미지가 없습니다.'
          }
        />
      )}
      {!compact && regions.length > 0 && (
        <div className="table-scroll" role="region" tabIndex={0} aria-label="검사 영역 표">
          <table>
            <caption className="sr-only">원본 픽셀 좌표와 영역별 AI 증거</caption>
            <thead>
              <tr>
                <th scope="col">영역</th>
                <th scope="col">유형</th>
                <th scope="col">원본 박스 xyxy</th>
                <th scope="col">크롭 xyxy</th>
                <th scope="col">보정 분류 불량 점수</th>
                <th scope="col">원시 이상 점수</th>
              </tr>
            </thead>
            <tbody>
              {regions.map(({ id, box, crop, label, object }) => {
                const calibrated = object.classification?.calibrated_defect_score
                const raw = object.anomaly?.raw_score
                return (
                  <tr key={id} data-active={id === active}>
                    <td>
                      <Button
                        aria-pressed={id === active}
                        onFocus={() => setActive(id)}
                        onClick={() => setActive(id)}
                      >
                        {label}
                      </Button>
                    </td>
                    <td>
                      {defectName(object.decision.defect_type) ??
                        (object.decision.rule === 'unknown_anomaly' ? '유형 미확정 이상' : '—')}
                    </td>
                    <td>
                      {[box.x, box.y, box.x + box.width, box.y + box.height]
                        .map((value) => Number(value.toFixed(3)))
                        .join(', ')}
                    </td>
                    <td>{[crop.x, crop.y, crop.x + crop.width, crop.y + crop.height].join(', ')}</td>
                    <td>
                      <ScoreDisplay
                        value={typeof calibrated === 'number' ? calibrated : null}
                        kind="ratio"
                      />
                    </td>
                    <td>
                      <ScoreDisplay value={typeof raw === 'number' ? raw : null} />
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {!compact &&
        regions.map(
          ({ id, label, object }) =>
            id === active && <RegionEvidence key={id} label={label} object={object} />,
        )}
    </>
  )
}

type Region = NonNullable<Schema['InspectionDetail']['ai_evidence']>['objects'][number]
const score = (value: unknown) => (typeof value === 'number' ? value : null)

function RegionEvidence({ label, object }: { label: string; object: Region }) {
  const values = [
    [
      '탐지 위치 신뢰도',
      '탐지기가 원본에서 영역 위치에 부여한 점수',
      object.detector.raw_score,
      'ratio',
    ],
    ['보정 위치 근거', '영역 위치에 대한 보정 점수', object.detector.calibrated_score, 'ratio'],
    [
      '보정 분류 불량 점수',
      '보정된 분류 출력에서 정상 클래스 점수를 뺀 값',
      object.classification?.calibrated_defect_score,
      'ratio',
    ],
    [
      '원시 이상 점수',
      'PatchCore가 산출한 이상 점수. 단위는 모델에 따라 결정됩니다.',
      object.anomaly?.raw_score,
      'raw',
    ],
    ['보정 이상 근거', '이상 점수의 로지스틱 보정 결과', object.anomaly?.calibrated_score, 'ratio'],
    [
      '정상 분위수',
      '정상 참조 분포에서 원시 점수의 상대 위치',
      object.anomaly?.normal_quantile,
      'ratio',
    ],
  ] as const
  const classes = object.classification?.class_order
  const scores = object.classification?.class_scores
  const prediction = object.classification?.predicted_class
  const rule = object.decision.rule
  const missing = object.decision.missing_evidence
  const reasons = decisionExplanations([
    ...(typeof rule === 'string' ? [rule] : []),
    ...(Array.isArray(missing)
      ? missing.filter((code): code is string => typeof code === 'string')
      : []),
  ])
  return (
    <section className="region-evidence" aria-label={`${label} 판정 근거`}>
      <h3>{label} 판정 근거</h3>
      {reasons.length > 0 && (
        <ul>
          {reasons.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      )}
      <dl className="definition-list">
        {values.map(([name, meaning, value, kind]) => (
          <div key={name}>
            <dt>
              <span title={meaning}>{name}</span>
              <small className="score-meaning">{meaning}</small>
            </dt>
            <dd>
              <ScoreDisplay value={score(value)} kind={kind} />
            </dd>
          </div>
        ))}
        <div>
          <dt>분류 출력</dt>
          <dd>{prediction === 'normal' ? '정상' : (defectName(prediction) ?? '—')}</dd>
        </div>
        {Array.isArray(classes) &&
          Array.isArray(scores) &&
          classes.map(
            (name, index) =>
              typeof name === 'string' && (
                <div key={index}>
                  <dt>{name === 'normal' ? '정상' : (defectName(name) ?? name)} 클래스 점수</dt>
                  <dd>
                    <ScoreDisplay value={score(scores[index])} kind="ratio" />
                  </dd>
                </div>
              ),
          )}
        <div>
          <dt>영역 판정 규칙</dt>
          <dd>{typeof object.decision.rule === 'string' ? object.decision.rule : '—'}</dd>
        </div>
      </dl>
      <details>
        <summary>영역 원본 근거</summary>
        <pre className="evidence-json">{JSON.stringify(object, null, 2)}</pre>
      </details>
    </section>
  )
}

export function InspectionThumbnail({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  return failed ? (
    <span className="thumbnail-missing">이미지 없음</span>
  ) : (
    <img className="thumbnail" src={src} alt={alt} loading="lazy" onError={() => setFailed(true)} />
  )
}
