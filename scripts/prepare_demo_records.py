"""Generate synthetic CSV and XLSX examples for an isolated Task 2 demonstration."""

import argparse
import csv
from datetime import date, timedelta
from pathlib import Path

from openpyxl import Workbook

KOREAN = ("제품코드", "검사일시", "검사공정", "판정결과", "불량유형", "출처ID")
ENGLISH = ("Part", "Time", "Stage", "Verdict", "Type", "Source")
DEFECTS = ("cold_solder", "misalignment", "short", "missing", "tombstone")


def write_csv(path, header, rows, encoding="utf-8"):
    with path.open("x", encoding=encoding, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def generate(output, end):
    output.mkdir(parents=True)
    rows = []
    for index, defect in enumerate(DEFECTS):
        day = end - timedelta(days=4 - index)
        for judgment, defect_type in (("normal", ""), ("defective", defect)):
            rows.append(("DEMO-PCB", f"{day.isoformat()}T10:15:00+09:00", "DEMO-SMT",
                         judgment, defect_type, f"synthetic-{index}-{judgment}"))
    write_csv(output / "synthetic-inspections.csv", KOREAN, rows, "utf-8-sig")
    book = Workbook()
    book.active.title = "Readme"
    book.active.append(["Synthetic demonstration records. Select Inspection to import."])
    sheet = book.create_sheet("Inspection")
    sheet.append(ENGLISH)
    for product, timestamp, process, judgment, defect_type, identity in rows:
        sheet.append([product, timestamp, process, "OK" if judgment == "normal" else "NG",
                      defect_type, identity + "-xlsx"])
    book.save(output / "synthetic-inspections.xlsx")
    book.close()
    normal = rows[0]
    bad = (*normal[:3], "INVALID", *normal[4:])
    wrong_date = (normal[0], "not-a-date", *normal[2:])
    conflict = (*normal[:3], "defective", "short", normal[-1])
    write_csv(output / "synthetic-missing-columns.csv", ENGLISH[:2], [normal[:2]])
    write_csv(output / "synthetic-invalid-judgment.csv", ENGLISH, [bad])
    write_csv(output / "synthetic-invalid-timestamp.csv", ENGLISH, [wrong_date])
    write_csv(output / "synthetic-duplicate-row.csv", ENGLISH, [normal, normal])
    write_csv(output / "synthetic-conflicting-row.csv", ENGLISH, [normal, conflict])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory.")
    parser.add_argument("--end-date", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    generate(args.output, args.end_date)
