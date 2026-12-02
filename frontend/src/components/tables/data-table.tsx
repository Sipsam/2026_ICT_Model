import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from '@tanstack/react-table'
import { EmptyState, ErrorState, LoadingState } from '../common/presentation'
import { Button } from '../ui/primitives'

export function DataTable<Row, Value = unknown>({
  rows,
  columns,
  getRowId,
  label,
  empty,
  loading,
  error,
  retry,
  pagination,
}: {
  rows: Row[]
  columns: ColumnDef<Row, Value>[]
  getRowId?: (row: Row) => string
  label: string
  empty: string
  loading?: boolean
  error?: Error | null
  retry?: () => void
  pagination?: { previous?: () => void; next?: () => void }
}) {
  const table = useReactTable({
    data: rows,
    columns,
    getRowId,
    getCoreRowModel: getCoreRowModel(),
    manualFiltering: true,
    manualPagination: true,
  })
  if (loading) return <LoadingState label={`${label} 불러오는 중`} />
  if (error) return <ErrorState error={error} retry={retry} />
  if (!rows.length && !pagination?.previous) return <EmptyState message={empty} />
  return (
    <>
      <div className="table-scroll" tabIndex={0} role="region" aria-label={label}>
        <table>
          <caption className="sr-only">{label}</caption>
          <thead>
            {table.getHeaderGroups().map((group) => (
              <tr key={group.id}>
                {group.headers.map((header) => (
                  <th
                    key={header.id}
                    colSpan={header.colSpan}
                    scope={header.colSpan > 1 ? 'colgroup' : 'col'}
                  >
                    {header.isPlaceholder
                      ? null
                      : flexRender(header.column.columnDef.header, header.getContext())}
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody>
            {table.getRowModel().rows.map((row) => (
              <tr key={row.id}>
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!rows.length && <EmptyState message={empty} />}
      {pagination && (pagination.previous || pagination.next) && (
        <nav aria-label="이력 페이지" className="pagination">
          <Button onClick={pagination.previous} disabled={!pagination.previous}>
            이전
          </Button>
          <Button onClick={pagination.next} disabled={!pagination.next}>
            다음
          </Button>
        </nav>
      )}
    </>
  )
}
