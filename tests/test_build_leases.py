"""Tests for pipeline/build_leases.py, using the sample data in data/sample/."""

import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline.build_leases import LEASES_COLUMNS, build_leases, save_leases

SAMPLE_LEASE_CYCLE = Path("data/sample/raw/lease_cycle_sample.dsv")
SAMPLE_WELLS = Path("data/sample/raw/well_completion_sample.dsv")
SAMPLE_LEASES = Path("data/sample/leases.parquet")
SAMPLE_INFO = json.loads(Path("data/sample/sample_info.json").read_text())


@pytest.fixture(scope="module")
def leases() -> pd.DataFrame:
    return build_leases(SAMPLE_LEASE_CYCLE, SAMPLE_WELLS)


def test_matches_sample_leases(leases):
    # The sample table is not stored in key order, so sort it before comparing
    expected = pd.read_parquet(SAMPLE_LEASES).sort_values("lease_key").reset_index(drop=True)
    pd.testing.assert_frame_equal(leases, expected)


def test_schema(leases):
    assert list(leases.columns) == LEASES_COLUMNS
    assert pd.api.types.is_integer_dtype(leases["wells"])


def test_one_row_per_lease(leases):
    assert leases["lease_key"].is_unique


def test_lease_key_format(leases):
    assert leases["lease_key"].str.match(r"^08-\d+-[OG]$").all()
    rebuilt = leases["district"] + "-" + leases["lease_number"] + "-" + leases["oil_gas_code"]
    assert (rebuilt == leases["lease_key"]).all()


def test_never_producing_leases_excluded(leases):
    # Rule 3: 200 leases in the raw sample, 10 never produced
    expected = SAMPLE_INFO["leases_chosen"] - SAMPLE_INFO["leases_never_producing"]
    assert len(leases) == expected == 190


def test_latest_operator_is_used(leases):
    # Lease 08-039521-G changed operator; the table keeps the most recent one
    row = leases.set_index("lease_key").loc["08-039521-G"]
    assert row["operator_name"] == "SCOUT ENERGY MANAGEMENT LLC"


def test_multi_county_lease_uses_county_with_most_wells(leases):
    # Lease 08-36874-O has 6 wells in UPTON and 4 in MIDLAND
    row = leases.set_index("lease_key").loc["08-36874-O"]
    assert row["county"] == "UPTON"
    assert row["wells"] == 10


def test_no_rows_raises():
    with pytest.raises(ValueError, match="No producing District 08 leases"):
        build_leases(SAMPLE_LEASE_CYCLE, SAMPLE_WELLS, start_month="202701")


def test_save_writes_readable_parquet(tmp_path):
    out = tmp_path / "processed" / "leases.parquet"
    df = save_leases(SAMPLE_LEASE_CYCLE, SAMPLE_WELLS, out)
    pd.testing.assert_frame_equal(pd.read_parquet(out), df)
