import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { Schema } from '../../lib/api'
import { defects, EmptyState, judgments, number, ScoreDisplay } from '../common/presentation'

const palette = [1, 2, 3, 4, 5].map((index) => `var(--color-chart-${index})`)
const typePalette = Object.keys(defects)
const trend = [
  ['normal', palette[1]],
  ['defective', palette[2]],
  ['review_required', palette[3]],
  ['inference_failed', palette[4]],
] as const

type Counts = Schema['TypeFrequency'][]
const asData = (items: Counts) => items.map((item) => ({ ...item, name: defects[item.code] }))

function TypeTable({ items }: { items: Counts }) {
  return (
    <div className="table-scroll" role="region" aria-label="유형별 집계" tabIndex={0}>
      <table>
        <caption className="sr-only">유형별 건수 및 비율</caption>
        <thead>
          <tr>
            <th scope="col">불량 유형</th>
            <th scope="col">건수</th>
            <th scope="col">비율</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item) => (
            <tr key={item.code}>
              <th scope="row">
                <span
                  className="chart-swatch"
                  aria-hidden="true"
                  style={{ background: palette[typePalette.indexOf(item.code)] }}
                />
                {defects[item.code]}
              </th>
              <td>{number.format(item.count)}</td>
              <td>
                <ScoreDisplay value={item.proportion} kind="ratio" />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function DefectDistribution({ distribution }: { distribution: Schema['Distribution'] }) {
  const { types, occurrence_count: total } = distribution
  if (
    !total &&
    !distribution.unknown_anomaly_inspection_count &&
    !distribution.untyped_inspection_count
  ) {
    return <EmptyState message="집계할 불량 유형이 없습니다." />
  }
  return (
    <>
      <div className="distribution-body">
        {total > 0 && (
          <div className="donut" aria-hidden="true">
            <ResponsiveContainer width="100%" height={184}>
              <PieChart accessibilityLayer={false}>
                <Pie
                  data={asData(types)}
                  nameKey="name"
                  dataKey="count"
                  innerRadius="57%"
                  outerRadius="83%"
                  isAnimationActive={false}
                >
                  {types.map(({ code }) => (
                    <Cell key={code} fill={palette[typePalette.indexOf(code)]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
            <div className="donut-total">
              유형 발생<strong>{number.format(total)}</strong>
            </div>
          </div>
        )}
        <TypeTable items={types} />
      </div>
      <p className="chart-note">
        분모 {number.format(total)}건 · 유형 미지정 {distribution.untyped_inspection_count}건 · 유형
        미확정 이상 {distribution.unknown_anomaly_inspection_count}건
      </p>
    </>
  )
}

export function InspectionTrend({ items, timezone }: { items: Schema['Volume'][]; timezone?: string }) {
  if (!items.length || !items.some((item) => item.total > 0))
    return <EmptyState message="기간 내 검사 기록이 없습니다." />
  return (
    <>
      <div aria-hidden="true">
        <ResponsiveContainer width="100%" height={194}>
          <LineChart
            data={items}
            margin={{ top: 8, right: 10, left: 0, bottom: 0 }}
            accessibilityLayer={false}
          >
            <CartesianGrid vertical={false} stroke="var(--color-border)" />
            <XAxis dataKey="date" tickFormatter={(date: string) => date.slice(5)} minTickGap={18} />
            <YAxis width={31} allowDecimals={false} />
            <Tooltip />
            <Legend />
            {trend.map(([key, color]) => (
              <Line
                key={key}
                dataKey={key}
                name={judgments[key].label}
                stroke={color}
                strokeWidth={2}
                dot={items.length === 1}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="chart-note">
        {items[0]?.date} ~ {items.at(-1)?.date} {timezone && `· ${timezone}`}
      </p>
      <details>
        <summary>일별 검사 건수 표</summary>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="일별 검사 건수">
          <table>
            <caption className="sr-only">일별 검사 건수</caption>
            <thead>
              <tr>
                <th scope="col">일자</th>
                <th scope="col">합계</th>
                {trend.map(([key]) => (
                  <th key={key} scope="col">
                    {judgments[key].label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.date}>
                  <th scope="row">{item.date}</th>
                  <td>{item.total}</td>
                  {trend.map(([key]) => (
                    <td key={key}>{item[key]}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  )
}

export function TopDefects({ items }: { items: Counts }) {
  if (!items.some((item) => item.count > 0)) return <EmptyState message="표시할 불량 유형이 없습니다." />
  return (
    <>
      <div aria-hidden="true">
        <ResponsiveContainer width="100%" height={194}>
          <BarChart data={asData(items)} layout="vertical" accessibilityLayer={false}>
            <YAxis type="category" dataKey="name" width={74} axisLine={false} tickLine={false} />
            <XAxis type="number" allowDecimals={false} />
            <Tooltip />
            <Bar dataKey="count" name="발생 건수" isAnimationActive={false}>
              {items.map(({ code }) => (
                <Cell key={code} fill={palette[typePalette.indexOf(code)]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary>유형별 건수와 비율 표</summary>
        <TypeTable items={items} />
      </details>
    </>
  )
}
