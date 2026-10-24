"""Unit tests for the scorecard's table flags -- review signals, not gates."""

from kdigo_guideline_rag.ingest.chunker import Chunk
from kdigo_guideline_rag.ingest.scorecard import is_merged_numbers, table_flags


def _table(text: str, page: int = 1) -> Chunk:
    return Chunk(text=text, source_guideline="G", label_type="Table", page=page)


COLLAPSED = _table(
    "Figure 74| Frequency of organ involvement in AAV.\n\n"
    "| Organ system | MPA (%) | GPA (%) |\n"
    "|---|---|---|\n"
    "| Cutaneous Kidney Pulmonary Ear, nose, and throat | 40 90 50 35 | 40 80 90 90 |",
    page=200,
)
CLEAN = _table(
    "Table 4| GRADE system.\n\n| Grade | Quality |\n|---|---|\n| A | High |\n| B | Moderate |\n| C | Low |",
    page=74,
)
HEAT_MAP = _table(
    "|  |  | A1 | A2 |\n|---|---|---|---|\n|  |  | <30 mg/g | 30-300 mg/g |\n| G1 |  |  |  |\n| G2 |  |  |  |",
    page=11,
)


def test_merged_numbers_catches_collapsed_rows_and_forest_axes_but_not_ranges() -> None:
    assert is_merged_numbers("40 90 50 35 60")  # one value per row, run together
    assert is_merged_numbers("0.75 0.5 1.00 1.25 1.50")  # forest-plot axis ticks
    assert not is_merged_numbers("30-300 mg/g 3-30 mg/mmol")
    assert not is_merged_numbers("0.68 (0.54, 0.86)")
    assert not is_merged_numbers("Age 40 to 75 years")


def test_table_flags_names_flagged_tables_by_page_and_caption() -> None:
    narrative = Chunk(text="Values 1 2 3 4 in prose.", source_guideline="G")
    flags = table_flags([COLLAPSED, CLEAN, HEAT_MAP, narrative])
    assert flags == {"merged_numbers": ["p200 Figure 74"], "mostly_empty": ["p11 A1"]}
