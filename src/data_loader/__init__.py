"""Data loading: builds the ``Market`` the engine and strategies read from.

It provides market data only (prices, returns, the index universe, the expiry
calendar and option quotes on request) and makes no trading decisions.

  calendar.py     trading days and listed monthly expiries
  market.py       Market, the point-in-time MarketView strategies get, and the
                  OptionSource interface
  wrds_loader.py  the WRDS implementation (OptionMetrics, CRSP) with a parquet cache
  config.py       data settings
"""

from .calendar import monthly_expiries, third_friday
from .config import DataConfig
from .market import Market, MarketCalendar, MarketView, OptionSource
from .wrds_loader import WrdsClient, WrdsOptionSource, load_market

__all__ = [
    "DataConfig", "Market", "MarketCalendar", "MarketView", "OptionSource",
    "WrdsClient", "WrdsOptionSource", "load_market", "monthly_expiries", "third_friday",
]
