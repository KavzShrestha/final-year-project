"""The baseline dispersion strategy of Driessen, Maenhout & Vilkov (2009): short
S&P 100 index straddles, long vega-matched straddles on its members, the whole
position delta-hedged with the index.

  strategy.py   DispersionStrategy: schedule, positions, diagnostics
  selection.py  entry dates, the paper's quote filters, ATM straddles
  config.py     DispersionConfig
"""

from .config import DispersionConfig
from .selection import choose_expiry, expiry_cycles, filter_quotes, select_atm_straddles
from .strategy import DispersionStrategy, average_correlation, vega_matched_quantities

__all__ = ["DispersionConfig", "DispersionStrategy", "average_correlation", "choose_expiry", "expiry_cycles",
           "filter_quotes", "select_atm_straddles", "vega_matched_quantities"]
