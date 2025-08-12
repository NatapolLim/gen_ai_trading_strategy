"""
Strategy Version 36
Strategy Idea: Low Timeframe Trading (5 min - 1 hour)

On short timeframes, the most effective concept is often Mean Reversion. This is the idea that price acts like a rubber band, making quick, temporary stretches away from a central average and then snapping back.

Goal: To capture small, frequent profits from these "snap-back" movements. This is often called scalping.

Psychology: This is a high-speed, high-stress environment. The goal is a high win rate, accepting that each win will be small. Discipline is key, as a single large loss can wipe out dozens of wins.

Best Concepts & Indicators:

VWAP (Volume-Weighted Average Price): The ultimate "center of gravity" for the day. Strategies often involve buying when the price is far below the VWAP and selling when it returns to it.

Bollinger Bands: These bands create a dynamic channel around a moving average. When the price touches the upper or lower band, it's considered "stretched" and likely to revert to the middle band.

Fast EMAs (e.g., 9-period, 21-period): Used to identify immediate shifts in momentum that signal the start of a snap-back.
Generation Mode: new
Timestamp: 2025-08-12 22:32:56
Base Version: None
Corrections Applied: 2
"""

from backtesting import Strategy
from backtesting.lib import crossover
import talib
import pandas as pd
import numpy as np


class MeanReversionScalp(Strategy):
    """
    Improved Mean Reversion Scalping Strategy tuned for higher-frequency (tight, more frequent) trading.
    Improvements made:
      - Loosened entry conditions (softer, more HFT-friendly signals) using OR combinations instead of strict AND.
      - Added RSI and MACD histogram to provide momentum confirmation when price is near bands.
      - Use ATR to set dynamic SL/TP in ticks/fractional price space (adapts to volatility).
      - Added small cooldown between trades and max_hold_bars to limit overtrading and reduce churn.
      - Use smaller indicator periods for faster responsiveness on low timeframes.
      - Soft VWAP bias instead of hard requirement (favors entries towards intraday mean).
      - Added comments explaining each enhancement.
    """

    # Tunable parameters (shorter for HFT)
    vwap_len = 6          # shorter VWAP lookback for intraday/high-freq responsiveness
    bb_len = 14           # shorter BB length
    bb_std = 2.0
    ema_fast = 5
    ema_slow = 13

    rsi_period = 7        # quick RSI
    rsi_oversold = 30
    rsi_overbought = 70

    macd_fast = 6         # faster MACD for high freq
    macd_slow = 13
    macd_signal = 5

    atr_period = 14       # ATR to size SL/TP based on volatility
    tp_atr_mult = 1.2     # Take profit as multiple of ATR (loose / small for HFT)
    sl_atr_mult = 1.8     # Stop loss as multiple of ATR

    min_sl = 0.0010       # Minimum fractional SL (0.1%)
    max_sl = 0.02         # Maximum fractional SL (2%)

    trade_size = 0.05     # fraction of equity to use per trade (reduces size for HFT)
    max_hold_bars = 8     # shorter maximum hold time for scalping
    min_bars_between_trades = 2  # cooldown to avoid immediate re-entries

    # Looseness slack: allow entries slightly inside the bands/VWAP instead of strictly outside
    bb_slack = 0.002      # 0.2% slack
    vwap_slack = 0.002

    def init(self):
        # VWAP computed manually: typical_price = (H+L+C)/3
        def _vwap(h, l, c, v, length):
            tp = (pd.Series(h) + pd.Series(l) + pd.Series(c)) / 3.0
            vol = pd.Series(v)
            num = (tp * vol).rolling(window=length, min_periods=1).sum()
            den = vol.rolling(window=length, min_periods=1).sum()
            return num / den

        # shorter lookbacks for HFT
        self.vwap = self.I(_vwap, self.data.High, self.data.Low, self.data.Close, self.data.Volume, self.vwap_len)

        # Bollinger Bands via TA-Lib
        self.bb_upper = self.I(lambda c: talib.BBANDS(c, timeperiod=self.bb_len, nbdevup=self.bb_std,
                                                     nbdevdn=self.bb_std)[0], self.data.Close)
        self.bb_middle = self.I(lambda c: talib.BBANDS(c, timeperiod=self.bb_len, nbdevup=self.bb_std,
                                                      nbdevdn=self.bb_std)[1], self.data.Close)
        self.bb_lower = self.I(lambda c: talib.BBANDS(c, timeperiod=self.bb_len, nbdevup=self.bb_std,
                                                      nbdevdn=self.bb_std)[2], self.data.Close)

        # Fast EMAs for quick momentum detection
        # Note: overwriting the parameter names with indicator series is intentional and common in backtesting.py examples
        self.ema_fast = self.I(talib.EMA, self.data.Close, self.ema_fast)
        self.ema_slow = self.I(talib.EMA, self.data.Close, self.ema_slow)

        # RSI for overbought/oversold softness
        self.rsi = self.I(talib.RSI, self.data.Close, self.rsi_period)

        # MACD histogram (momentum confirmation)
        self.macd_hist = self.I(lambda c: talib.MACD(c, fastperiod=self.macd_fast,
                                                     slowperiod=self.macd_slow,
                                                     signalperiod=self.macd_signal)[2],
                                self.data.Close)

        # ATR for dynamic SL/TP sizing
        self.atr = self.I(talib.ATR, self.data.High, self.data.Low, self.data.Close, self.atr_period)

        # Track entry and last exit bar for cooldown and max hold logic
        self._entry_bar = None
        self._last_exit_bar = -999

    def _compute_sl_tp_prices(self, price, side='long'):
        """
        Compute absolute TP and SL price levels based on ATR multipliers.
        Ensures SL fractional distance is within min_sl and max_sl.
        Returns (tp_price, sl_price) absolute prices suitable to pass to buy/sell.
        """
        atr = max(1e-9, float(self.atr[-1]))  # avoid zero
        tp_abs = atr * self.tp_atr_mult
        sl_abs = atr * self.sl_atr_mult

        # Convert to fractional distances and clamp SL
        tp_frac = max(1e-6, tp_abs / price)
        sl_frac = max(self.min_sl, min(self.max_sl, sl_abs / price))

        if side == 'long':
            tp_price = price * (1.0 + tp_frac)
            sl_price = price * (1.0 - sl_frac)
        else:  # short
            tp_price = price * (1.0 - tp_frac)
            sl_price = price * (1.0 + sl_frac)

        return tp_price, sl_price

    def next(self):
        price = float(self.data.Close[-1])
        current_bar = len(self.data.Close) - 1

        # If currently long, consider exits
        if self.position.is_long:
            # keep tighter exit rules: exit on reversion to middle band or VWAP or opposing EMA cross or time expiry
            exit_by_bb = crossover(self.data.Close, self.bb_middle)
            exit_by_vwap = crossover(self.data.Close, self.vwap)
            exit_by_ema = crossover(self.ema_slow, self.ema_fast)  # slow crossing above fast -> momentum flipped down
            if (exit_by_bb or exit_by_vwap or exit_by_ema or
                    (self._entry_bar is not None and (current_bar - self._entry_bar) >= self.max_hold_bars)):
                self.position.close()
                self._last_exit_bar = current_bar
                self._entry_bar = None
                return

        # If currently short, consider exits
        if self.position.is_short:
            exit_by_bb = crossover(self.bb_middle, self.data.Close)
            exit_by_vwap = crossover(self.vwap, self.data.Close)
            exit_by_ema = crossover(self.ema_fast, self.ema_slow)  # fast crossing above slow -> momentum flipped up
            if (exit_by_bb or exit_by_vwap or exit_by_ema or
                    (self._entry_bar is not None and (current_bar - self._entry_bar) >= self.max_hold_bars)):
                self.position.close()
                self._last_exit_bar = current_bar
                self._entry_bar = None
                return

        # Respect cooldown between trades (helps prevent whipsawing)
        if (current_bar - self._last_exit_bar) < self.min_bars_between_trades:
            return

        # LOSENED ENTRY CONDITIONS (OR-based / soft bias)
        price_below_bb = price <= (self.bb_lower[-1] * (1.0 + self.bb_slack))
        price_crossed_below_bb = crossover(self.bb_lower, self.data.Close)  # lower band crossed above price -> price broke below
        rsi_ok_long = self.rsi[-1] <= self.rsi_oversold
        macd_hist_rising = (self.macd_hist[-1] > self.macd_hist[-2]) if len(self.macd_hist) > 1 else False
        vwap_bias_long = price < (self.vwap[-1] * (1.0 + self.vwap_slack))

        price_above_bb = price >= (self.bb_upper[-1] * (1.0 - self.bb_slack))
        price_crossed_above_bb = crossover(self.data.Close, self.bb_upper)  # price crossing above upper band
        rsi_ok_short = self.rsi[-1] >= self.rsi_overbought
        macd_hist_falling = (self.macd_hist[-1] < self.macd_hist[-2]) if len(self.macd_hist) > 1 else False
        vwap_bias_short = price > (self.vwap[-1] * (1.0 - self.vwap_slack))

        # EMA momentum filter for directional bias (fast vs slow)
        ema_bullish = self.ema_fast[-1] > self.ema_slow[-1]
        ema_bearish = self.ema_fast[-1] < self.ema_slow[-1]

        # LONG ENTRY: loosened - any supportive signal combined with soft bias
        long_signal = (
            (price_below_bb or price_crossed_below_bb or rsi_ok_long or macd_hist_rising)
            and (vwap_bias_long or ema_bullish)
        )

        # SHORT ENTRY: loosened - any supportive signal combined with soft bias
        short_signal = (
            (price_above_bb or price_crossed_above_bb or rsi_ok_short or macd_hist_falling)
            and (vwap_bias_short or ema_bearish)
        )

        # Execute Long
        if long_signal and not self.position:
            tp_price, sl_price = self._compute_sl_tp_prices(price, side='long')
            # Place absolute TP/SL prices to avoid interpretation as tiny absolute prices
            self.buy(size=self.trade_size, tp=tp_price, sl=sl_price)
            self._entry_bar = current_bar
            return

        # Execute Short
        if short_signal and not self.position:
            tp_price, sl_price = self._compute_sl_tp_prices(price, side='short')
            self.sell(size=self.trade_size, tp=tp_price, sl=sl_price)
            self._entry_bar = current_bar
            return

        # No action otherwise
        return