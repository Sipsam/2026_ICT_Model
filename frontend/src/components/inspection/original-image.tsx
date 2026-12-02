import { useState } from 'react'
import { z } from 'zod'
import { type Schema } from '../../lib/api'
import { defects, EmptyState, ScoreDisplay } from '../common/presentation'
import { Button } from '../ui/primitives'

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
}: {
  src?: string
  alt: string
  width?: number
  height?: number
  objects: NonNullable<Schema['InspectionDetail']['ai_evidence']>['objects']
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
        <div className="roi-frame" style={{ aspectRatio: width / height }}>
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
        <EmptyState message="원본 이미지가 없습니다." />
      )}
      {regions.length > 0 && (
        <div className="table-scroll" role="region" tabIndex={0} aria-label="검사 영역 표">
          <table>
            <caption className="sr-only">원본 픽셀 좌표와 영역별 AI 증거</caption>
            <thead>
              <tr>
                <th scope="col">영역</th>
                <th scope="col">유형</th>
                <th scope="col">크롭 xyxy</th>
                <th scope="col">보정 분류 불량 점수</th>
                <th scope="col">원시 이상 점수</th>
              </tr>
            </thead>
            <tbody>
              {regions.map(({ id, crop, label, object }) => {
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
    </>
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
