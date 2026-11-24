"""Shared folder names for the SMT ingestion and migration workflows."""

import re

DEFECTS = {
    '냉납': 'cold_solder',
    '밀림': 'misalignment',
    '쇼트': 'short',
    '미삽': 'missing_component',
    '일어섬': 'tombstone',
}
PREFIXES = {
    'TL_': ('train', 'annotations'),
    'VL_': ('validation', 'annotations'),
    'TS_이미지데이터_': ('train', 'images'),
    'VS_이미지데이터_': ('validation', 'images'),
    'TS_센서데이터_': ('train', 'sensors'),
    'VS_센서데이터_': ('validation', 'sensors'),
}
PATTERN = re.compile(r'^납땜공정_(정상|불량)_(\d+)\.([^/\\]+)$')
MAIN_SOLDERING_TYPES = (
    '미납', '냉납', '밀림', '쇼트', '오삽', '미삽', '역삽', '뒤집힘',
    '일어섬', '납볼', '납금감,핀홀', '납고드름',
)


def translated(name: str, *, all_soldering_types: bool = False) -> str | None:
    for prefix, (split, kind) in PREFIXES.items():
        if not name.startswith(prefix):
            continue
        match = PATTERN.fullmatch(name[len(prefix):])
        if match is None:
            return None
        state_ko, number, label_ko = match.groups()
        category = DEFECTS.get(label_ko)
        if all_soldering_types and kind != 'sensors':
            if not any(number == str(index) and label_ko == label
                       for index, label in enumerate(MAIN_SOLDERING_TYPES, 1)):
                return None
            category = category or f'category-{number}'
        if category is None:
            return None
        state = 'normal' if state_ko == '정상' else 'defect'
        return f'{split}_{kind}_soldering_{state}_{category}'
    return None


