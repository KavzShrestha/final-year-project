from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class DataConfig:
    """Settings for loading the backtest data.

    Data comes from WRDS: OptionMetrics (option quotes, deltas, implied vols,
    underlying prices, returns and shares) and CRSP (market caps for the
    index universe). OptionMetrics option prices start in 1996.
    """

    start: str = "1996-01-01"
    end: str | None = None

    # WRDS login. Defaults to the WRDS_USERNAME environment variable; the password
    # comes from the pgpass file created by wrds.Connection().create_pgpass_file().
    wrds_username: str | None = field(default_factory=lambda: os.environ.get("WRDS_USERNAME"))

    # OptionMetrics security id of the S&P 100 index (OEX options).
    index_secid: int = 109764
    # Index universe, a stand-in for the S&P 100 (whose membership history isn't
    # complete on WRDS): the n largest stocks by market cap (CRSP) at the month-end
    # before each entry, among those with listed options, drawn from the S&P 500
    # ("sp500_top100") or from all US common stocks ("us_top100").
    universe: Literal["sp500_top100", "us_top100"] = "sp500_top100"
    n_members: int = 100
    # How many of the largest stocks per month to download before keeping those
    # with options (must exceed n_members).
    universe_buffer: int = 150

    # Largest option-chain window (calendar days to expiry) a strategy may request
    # in one call, so a careless request can't download a year of quotes.
    max_chain_days: int = 120

    # WRDS query results are cached here as parquet.
    cache_dir: Path = Path("data/cache")
