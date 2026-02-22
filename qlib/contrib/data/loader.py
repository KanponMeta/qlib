from qlib.data.dataset.loader import QlibDataLoader


class Alpha101DL(QlibDataLoader):
    """WorldQuant Alpha101 factors adapted for qlib.

    Reference: Kakushadze, Z. (2016). "101 Formulaic Alphas"
    Implements ~30 factors computable from daily OHLCV data.
    Cross-sectional rank is approximated by time-series rank.
    """

    def __init__(self, config=None, **kwargs):
        _config = {
            "feature": self.get_feature_config(),
        }
        if config is not None:
            _config.update(config)
        super().__init__(config=_config, **kwargs)

    @staticmethod
    def get_feature_config():
        fields = []
        names = []

        # ── Volume-Price Correlation (ranked & raw) ──

        # WQ003: -corr(rank(open), rank(volume), 10)
        fields.append("-1*Corr(Rank($open, 20), Rank($volume, 20), 10)")
        names.append("WQ003")

        # WQ006: -corr(open, volume, 10)
        fields.append("-1*Corr($open, $volume, 10)")
        names.append("WQ006")

        # WQ044: -corr(high, rank(volume), 5)
        fields.append("-1*Corr($high, Rank($volume, 20), 5)")
        names.append("WQ044")

        # WQ_CORRCV: -corr(close, volume, 20)
        fields.append("-1*Corr($close, $volume, 20)")
        names.append("WQ_CORRCV")

        # WQ_CORDELTA: -corr(delta(close,1), delta(volume,1), 10)
        fields.append("-1*Corr($close-Ref($close,1), $volume-Ref($volume,1), 10)")
        names.append("WQ_CORDELTA")

        # ── Volume-Price Divergence ──

        # WQ012: sign(delta(volume)) * (-delta(close))
        fields.append("Sign($volume-Ref($volume,1))*(-1*($close-Ref($close,1))/$close)")
        names.append("WQ012")

        # WQ043: volume_surprise * negative_return
        fields.append("($volume/(Mean($volume,20)+1e-12)-1)*(-1*($close/Ref($close,1)-1))")
        names.append("WQ043")

        # WQ060: accumulation/distribution * volume_ratio
        fields.append("-(2*$close-$low-$high)/($high-$low+1e-12)*$volume/(Mean($volume,20)+1e-12)")
        names.append("WQ060")

        # WQ_SIGNVOL: signed volume flow (price direction * volume ratio)
        fields.append("Sign($close-Ref($close,1))*$volume/(Mean($volume,20)+1e-12)")
        names.append("WQ_SIGNVOL")

        # ── Gap Signals ──

        # WQ020: gap composite
        fields.append("-1*($open-Ref($high,1))/$close*($open-Ref($close,1))/$close*($open-Ref($low,1))/$close")
        names.append("WQ020")

        # WQ_GAP: overnight return
        fields.append("($open-Ref($close,1))/(Ref($close,1)+1e-12)")
        names.append("WQ_GAP")

        # WQ_GAPREV: gap * intraday return interaction
        fields.append("($open-Ref($close,1))/(Ref($close,1)+1e-12)*($close-$open)/($open+1e-12)")
        names.append("WQ_GAPREV")

        # ── Correlation Dynamics ──

        # WQ022: -delta(corr(high, volume, 5), 5) * std(close, 20)
        fields.append("-1*(Corr($high,$volume,5)-Ref(Corr($high,$volume,5),5))*Std($close,20)/$close")
        names.append("WQ022")

        # WQ_CORRHV10: corr(high, volume, 10)
        fields.append("Corr($high, $volume, 10)")
        names.append("WQ_CORRHV10")

        # ── Momentum Variations ──

        # WQ_MOM5V: volatility-adjusted 5d momentum
        fields.append("(Ref($close,5)/$close-1)/(Std($close/Ref($close,1)-1,20)+1e-12)")
        names.append("WQ_MOM5V")

        # WQ_MOM10V: volatility-adjusted 10d momentum
        fields.append("(Ref($close,10)/$close-1)/(Std($close/Ref($close,1)-1,20)+1e-12)")
        names.append("WQ_MOM10V")

        # WQ_MOM20V: volatility-adjusted 20d momentum
        fields.append("(Ref($close,20)/$close-1)/(Std($close/Ref($close,1)-1,20)+1e-12)")
        names.append("WQ_MOM20V")

        # WQ_MOMACCEL: momentum acceleration (5d mom - 20d mom)
        fields.append("(Ref($close,5)/$close-1)-(Ref($close,20)/$close-1)")
        names.append("WQ_MOMACCEL")

        # ── Liquidity / Illiquidity ──

        # WQ_AMIHUD5: Amihud illiquidity (5d)
        fields.append("Mean(Abs($close/Ref($close,1)-1)*1e8/($volume+1e-12),5)")
        names.append("WQ_AMIHUD5")

        # WQ_AMIHUD20: Amihud illiquidity (20d)
        fields.append("Mean(Abs($close/Ref($close,1)-1)*1e8/($volume+1e-12),20)")
        names.append("WQ_AMIHUD20")

        # WQ_TURNACCEL: turnover acceleration
        fields.append("Mean($volume,5)/(Mean($volume,20)+1e-12)-1")
        names.append("WQ_TURNACCEL")

        # ── Volatility Signals ──

        # WQ_VOLRAT: short/long volatility ratio
        fields.append("Std($close/Ref($close,1)-1,5)/(Std($close/Ref($close,1)-1,20)+1e-12)")
        names.append("WQ_VOLRAT")

        # WQ018: -(std(abs(close-open),5) + (close-open) + corr(close,open,10)) / close
        fields.append(
            "-(Std(Abs($close-$open),5)+($close-$open)+Corr($close,$open,10)*Std($close,5))/$close"
        )
        names.append("WQ018")

        # WQ_RANGEVOL: high-low range vs average
        fields.append("($high-$low)/(Mean($high-$low,20)+1e-12)-1")
        names.append("WQ_RANGEVOL")

        # ── Position / Range Indicators ──

        # WQ053: Williams %R style (12d)
        fields.append("($close-Min($low,12))/(Max($high,12)-Min($low,12)+1e-12)")
        names.append("WQ053")

        # WQ_CLOSEPOS5: close position in 5d range
        fields.append("($close-Min($low,5))/(Max($high,5)-Min($low,5)+1e-12)")
        names.append("WQ_CLOSEPOS5")

        # WQ_CLOSEPOS20: close position in 20d range
        fields.append("($close-Min($low,20))/(Max($high,20)-Min($low,20)+1e-12)")
        names.append("WQ_CLOSEPOS20")

        # ── Intraday Pattern ──

        # WQ_SHADOWUP: upper shadow ratio (relative to range)
        fields.append("($high-Greater($open,$close))/($high-$low+1e-12)")
        names.append("WQ_SHADOWUP")

        # WQ_SHADOWDN: lower shadow ratio
        fields.append("(Less($open,$close)-$low)/($high-$low+1e-12)")
        names.append("WQ_SHADOWDN")

        # WQ_BODYPOS: body center position in range
        fields.append("(($open+$close)/2-$low)/($high-$low+1e-12)")
        names.append("WQ_BODYPOS")

        return fields, names


class TSMomentumDL(QlibDataLoader):
    """Time-Series Momentum factors for cross-sectional stock selection.

    Based on Moskowitz et al. (2012) "Time Series Momentum", adapted for
    A-share cross-sectional prediction with multi-timeframe signals,
    volatility adjustment, and regime detection features.
    """

    def __init__(self, config=None, **kwargs):
        _config = {
            "feature": self.get_feature_config(),
        }
        if config is not None:
            _config.update(config)
        super().__init__(config=_config, **kwargs)

    @staticmethod
    def get_feature_config():
        fields = []
        names = []

        windows = [5, 10, 20, 60, 120]

        # ── Raw Momentum (multi-period returns) ──
        for d in windows:
            fields.append("Ref($close,%d)/$close-1" % d)
            names.append("MOM%d" % d)

        # ── Volatility-Adjusted Momentum (Sharpe-like) ──
        for d in windows:
            fields.append(
                "(Ref($close,%d)/$close-1)/(Std($close/Ref($close,1)-1,%d)+1e-12)" % (d, max(d, 10))
            )
            names.append("MOMADJ%d" % d)

        # ── Momentum Acceleration (short - long) ──
        pairs = [(5, 20), (5, 60), (10, 60), (20, 120)]
        for s, l in pairs:
            fields.append("(Ref($close,%d)/$close-1)-(Ref($close,%d)/$close-1)" % (s, l))
            names.append("MOMACCEL%d_%d" % (s, l))

        # ── Volume-Weighted Momentum ──
        for d in [5, 10, 20]:
            fields.append(
                "(Ref($close,%d)/$close-1)*Mean($volume,%d)/(Mean($volume,60)+1e-12)" % (d, d)
            )
            names.append("VWMOM%d" % d)

        # ── Trend Strength (R-squared of price) ──
        for d in [10, 20, 60]:
            fields.append("Rsquare($close,%d)" % d)
            names.append("TRENDR2_%d" % d)

        # ── Trend Direction (Slope of price) ──
        for d in [10, 20, 60]:
            fields.append("Slope($close,%d)/$close" % d)
            names.append("TRENDSLOPE_%d" % d)

        # ── Moving Average Alignment ──
        # MA ratio: short vs long (MA crossover signal)
        for s, l in [(5, 20), (5, 60), (10, 60), (20, 120)]:
            fields.append("Mean($close,%d)/Mean($close,%d)-1" % (s, l))
            names.append("MADEV%d_%d" % (s, l))

        # ── Regime Detection: Volatility Level ──
        for d in [10, 20, 60]:
            fields.append("Std($close/Ref($close,1)-1,%d)" % d)
            names.append("REGIME_VOL%d" % d)

        # Volatility ratio (short / long) — regime shift indicator
        fields.append("Std($close/Ref($close,1)-1,5)/(Std($close/Ref($close,1)-1,60)+1e-12)")
        names.append("REGIME_VOLRAT")

        # ── Regime: New Highs / New Lows ──
        for d in [20, 60]:
            fields.append("($close-Max($high,%d))/$close" % d)
            names.append("NEWHIGH%d" % d)
            fields.append("($close-Min($low,%d))/$close" % d)
            names.append("NEWLOW%d" % d)

        # ── Drawdown from peak ──
        for d in [20, 60]:
            fields.append("$close/Max($high,%d)-1" % d)
            names.append("DRAWDOWN%d" % d)

        # ── Volume Regime ──
        fields.append("Mean($volume,5)/(Mean($volume,60)+1e-12)")
        names.append("VOLREGIME_5_60")
        fields.append("Mean($volume,20)/(Mean($volume,60)+1e-12)")
        names.append("VOLREGIME_20_60")

        # ── Up/Down Momentum Asymmetry (RSI-style) ──
        for d in [10, 20]:
            fields.append(
                "Sum(Greater($close-Ref($close,1),0),{d})"
                "/(Sum(Abs($close-Ref($close,1)),{d})+1e-12)".format(d=d)
            )
            names.append("MOMASYM%d" % d)

        return fields, names


class Alpha360DL(QlibDataLoader):
    """Dataloader to get Alpha360"""

    def __init__(self, config=None, **kwargs):
        _config = {
            "feature": self.get_feature_config(),
        }
        if config is not None:
            _config.update(config)
        super().__init__(config=_config, **kwargs)

    @staticmethod
    def get_feature_config():
        # NOTE:
        # Alpha360 tries to provide a dataset with original price data
        # the original price data includes the prices and volume in the last 60 days.
        # To make it easier to learn models from this dataset, all the prices and volume
        # are normalized by the latest price and volume data ( dividing by $close, $volume)
        # So the latest normalized $close will be 1 (with name CLOSE0), the latest normalized $volume will be 1 (with name VOLUME0)
        # If further normalization are executed (e.g. centralization),  CLOSE0 and VOLUME0 will be 0.
        fields = []
        names = []

        for i in range(59, 0, -1):
            fields += ["Ref($close, %d)/$close" % i]
            names += ["CLOSE%d" % i]
        fields += ["$close/$close"]
        names += ["CLOSE0"]
        for i in range(59, 0, -1):
            fields += ["Ref($open, %d)/$close" % i]
            names += ["OPEN%d" % i]
        fields += ["$open/$close"]
        names += ["OPEN0"]
        for i in range(59, 0, -1):
            fields += ["Ref($high, %d)/$close" % i]
            names += ["HIGH%d" % i]
        fields += ["$high/$close"]
        names += ["HIGH0"]
        for i in range(59, 0, -1):
            fields += ["Ref($low, %d)/$close" % i]
            names += ["LOW%d" % i]
        fields += ["$low/$close"]
        names += ["LOW0"]
        for i in range(59, 0, -1):
            fields += ["Ref($vwap, %d)/$close" % i]
            names += ["VWAP%d" % i]
        fields += ["$vwap/$close"]
        names += ["VWAP0"]
        for i in range(59, 0, -1):
            fields += ["Ref($volume, %d)/($volume+1e-12)" % i]
            names += ["VOLUME%d" % i]
        fields += ["$volume/($volume+1e-12)"]
        names += ["VOLUME0"]

        return fields, names


class Alpha158DL(QlibDataLoader):
    """Dataloader to get Alpha158"""

    def __init__(self, config=None, **kwargs):
        _config = {
            "feature": self.get_feature_config(),
        }
        if config is not None:
            _config.update(config)
        super().__init__(config=_config, **kwargs)

    @staticmethod
    def get_feature_config(
        config={
            "kbar": {},
            "price": {
                "windows": [0],
                "feature": ["OPEN", "HIGH", "LOW", "VWAP"],
            },
            "rolling": {},
        }
    ):
        """create factors from config

        config = {
            'kbar': {}, # whether to use some hard-code kbar features
            'price': { # whether to use raw price features
                'windows': [0, 1, 2, 3, 4], # use price at n days ago
                'feature': ['OPEN', 'HIGH', 'LOW'] # which price field to use
            },
            'volume': { # whether to use raw volume features
                'windows': [0, 1, 2, 3, 4], # use volume at n days ago
            },
            'rolling': { # whether to use rolling operator based features
                'windows': [5, 10, 20, 30, 60], # rolling windows size
                'include': ['ROC', 'MA', 'STD'], # rolling operator to use
                #if include is None we will use default operators
                'exclude': ['RANK'], # rolling operator not to use
            }
        }
        """
        fields = []
        names = []
        if "kbar" in config:
            fields += [
                "($close-$open)/$open",
                "($high-$low)/$open",
                "($close-$open)/($high-$low+1e-12)",
                "($high-Greater($open, $close))/$open",
                "($high-Greater($open, $close))/($high-$low+1e-12)",
                "(Less($open, $close)-$low)/$open",
                "(Less($open, $close)-$low)/($high-$low+1e-12)",
                "(2*$close-$high-$low)/$open",
                "(2*$close-$high-$low)/($high-$low+1e-12)",
            ]
            names += [
                "KMID",
                "KLEN",
                "KMID2",
                "KUP",
                "KUP2",
                "KLOW",
                "KLOW2",
                "KSFT",
                "KSFT2",
            ]
        if "price" in config:
            windows = config["price"].get("windows", range(5))
            feature = config["price"].get("feature", ["OPEN", "HIGH", "LOW", "CLOSE", "VWAP"])
            for field in feature:
                field = field.lower()
                fields += ["Ref($%s, %d)/$close" % (field, d) if d != 0 else "$%s/$close" % field for d in windows]
                names += [field.upper() + str(d) for d in windows]
        if "volume" in config:
            windows = config["volume"].get("windows", range(5))
            fields += ["Ref($volume, %d)/($volume+1e-12)" % d if d != 0 else "$volume/($volume+1e-12)" for d in windows]
            names += ["VOLUME" + str(d) for d in windows]
        if "rolling" in config:
            windows = config["rolling"].get("windows", [5, 10, 20, 30, 60])
            include = config["rolling"].get("include", None)
            exclude = config["rolling"].get("exclude", [])
            # `exclude` in dataset config unnecessary filed
            # `include` in dataset config necessary field

            def use(x):
                return x not in exclude and (include is None or x in include)

            # Some factor ref: https://guorn.com/static/upload/file/3/134065454575605.pdf
            if use("ROC"):
                # https://www.investopedia.com/terms/r/rateofchange.asp
                # Rate of change, the price change in the past d days, divided by latest close price to remove unit
                fields += ["Ref($close, %d)/$close" % d for d in windows]
                names += ["ROC%d" % d for d in windows]
            if use("MA"):
                # https://www.investopedia.com/ask/answers/071414/whats-difference-between-moving-average-and-weighted-moving-average.asp
                # Simple Moving Average, the simple moving average in the past d days, divided by latest close price to remove unit
                fields += ["Mean($close, %d)/$close" % d for d in windows]
                names += ["MA%d" % d for d in windows]
            if use("STD"):
                # The standard diviation of close price for the past d days, divided by latest close price to remove unit
                fields += ["Std($close, %d)/$close" % d for d in windows]
                names += ["STD%d" % d for d in windows]
            if use("BETA"):
                # The rate of close price change in the past d days, divided by latest close price to remove unit
                # For example, price increase 10 dollar per day in the past d days, then Slope will be 10.
                fields += ["Slope($close, %d)/$close" % d for d in windows]
                names += ["BETA%d" % d for d in windows]
            if use("RSQR"):
                # The R-sqaure value of linear regression for the past d days, represent the trend linear
                fields += ["Rsquare($close, %d)" % d for d in windows]
                names += ["RSQR%d" % d for d in windows]
            if use("RESI"):
                # The redisdual for linear regression for the past d days, represent the trend linearity for past d days.
                fields += ["Resi($close, %d)/$close" % d for d in windows]
                names += ["RESI%d" % d for d in windows]
            if use("MAX"):
                # The max price for past d days, divided by latest close price to remove unit
                fields += ["Max($high, %d)/$close" % d for d in windows]
                names += ["MAX%d" % d for d in windows]
            if use("LOW"):
                # The low price for past d days, divided by latest close price to remove unit
                fields += ["Min($low, %d)/$close" % d for d in windows]
                names += ["MIN%d" % d for d in windows]
            if use("QTLU"):
                # The 80% quantile of past d day's close price, divided by latest close price to remove unit
                # Used with MIN and MAX
                fields += ["Quantile($close, %d, 0.8)/$close" % d for d in windows]
                names += ["QTLU%d" % d for d in windows]
            if use("QTLD"):
                # The 20% quantile of past d day's close price, divided by latest close price to remove unit
                fields += ["Quantile($close, %d, 0.2)/$close" % d for d in windows]
                names += ["QTLD%d" % d for d in windows]
            if use("RANK"):
                # Get the percentile of current close price in past d day's close price.
                # Represent the current price level comparing to past N days, add additional information to moving average.
                fields += ["Rank($close, %d)" % d for d in windows]
                names += ["RANK%d" % d for d in windows]
            if use("RSV"):
                # Represent the price position between upper and lower resistent price for past d days.
                fields += ["($close-Min($low, %d))/(Max($high, %d)-Min($low, %d)+1e-12)" % (d, d, d) for d in windows]
                names += ["RSV%d" % d for d in windows]
            if use("IMAX"):
                # The number of days between current date and previous highest price date.
                # Part of Aroon Indicator https://www.investopedia.com/terms/a/aroon.asp
                # The indicator measures the time between highs and the time between lows over a time period.
                # The idea is that strong uptrends will regularly see new highs, and strong downtrends will regularly see new lows.
                fields += ["IdxMax($high, %d)/%d" % (d, d) for d in windows]
                names += ["IMAX%d" % d for d in windows]
            if use("IMIN"):
                # The number of days between current date and previous lowest price date.
                # Part of Aroon Indicator https://www.investopedia.com/terms/a/aroon.asp
                # The indicator measures the time between highs and the time between lows over a time period.
                # The idea is that strong uptrends will regularly see new highs, and strong downtrends will regularly see new lows.
                fields += ["IdxMin($low, %d)/%d" % (d, d) for d in windows]
                names += ["IMIN%d" % d for d in windows]
            if use("IMXD"):
                # The time period between previous lowest-price date occur after highest price date.
                # Large value suggest downward momemtum.
                fields += ["(IdxMax($high, %d)-IdxMin($low, %d))/%d" % (d, d, d) for d in windows]
                names += ["IMXD%d" % d for d in windows]
            if use("CORR"):
                # The correlation between absolute close price and log scaled trading volume
                fields += ["Corr($close, Log($volume+1), %d)" % d for d in windows]
                names += ["CORR%d" % d for d in windows]
            if use("CORD"):
                # The correlation between price change ratio and volume change ratio
                fields += ["Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), %d)" % d for d in windows]
                names += ["CORD%d" % d for d in windows]
            if use("CNTP"):
                # The percentage of days in past d days that price go up.
                fields += ["Mean($close>Ref($close, 1), %d)" % d for d in windows]
                names += ["CNTP%d" % d for d in windows]
            if use("CNTN"):
                # The percentage of days in past d days that price go down.
                fields += ["Mean($close<Ref($close, 1), %d)" % d for d in windows]
                names += ["CNTN%d" % d for d in windows]
            if use("CNTD"):
                # The diff between past up day and past down day
                fields += ["Mean($close>Ref($close, 1), %d)-Mean($close<Ref($close, 1), %d)" % (d, d) for d in windows]
                names += ["CNTD%d" % d for d in windows]
            if use("SUMP"):
                # The total gain / the absolute total price changed
                # Similar to RSI indicator. https://www.investopedia.com/terms/r/rsi.asp
                fields += [
                    "Sum(Greater($close-Ref($close, 1), 0), %d)/(Sum(Abs($close-Ref($close, 1)), %d)+1e-12)" % (d, d)
                    for d in windows
                ]
                names += ["SUMP%d" % d for d in windows]
            if use("SUMN"):
                # The total lose / the absolute total price changed
                # Can be derived from SUMP by SUMN = 1 - SUMP
                # Similar to RSI indicator. https://www.investopedia.com/terms/r/rsi.asp
                fields += [
                    "Sum(Greater(Ref($close, 1)-$close, 0), %d)/(Sum(Abs($close-Ref($close, 1)), %d)+1e-12)" % (d, d)
                    for d in windows
                ]
                names += ["SUMN%d" % d for d in windows]
            if use("SUMD"):
                # The diff ratio between total gain and total lose
                # Similar to RSI indicator. https://www.investopedia.com/terms/r/rsi.asp
                fields += [
                    "(Sum(Greater($close-Ref($close, 1), 0), %d)-Sum(Greater(Ref($close, 1)-$close, 0), %d))"
                    "/(Sum(Abs($close-Ref($close, 1)), %d)+1e-12)" % (d, d, d)
                    for d in windows
                ]
                names += ["SUMD%d" % d for d in windows]
            if use("VMA"):
                # Simple Volume Moving average: https://www.barchart.com/education/technical-indicators/volume_moving_average
                fields += ["Mean($volume, %d)/($volume+1e-12)" % d for d in windows]
                names += ["VMA%d" % d for d in windows]
            if use("VSTD"):
                # The standard deviation for volume in past d days.
                fields += ["Std($volume, %d)/($volume+1e-12)" % d for d in windows]
                names += ["VSTD%d" % d for d in windows]
            if use("WVMA"):
                # The volume weighted price change volatility
                fields += [
                    "Std(Abs($close/Ref($close, 1)-1)*$volume, %d)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, %d)+1e-12)"
                    % (d, d)
                    for d in windows
                ]
                names += ["WVMA%d" % d for d in windows]
            if use("VSUMP"):
                # The total volume increase / the absolute total volume changed
                fields += [
                    "Sum(Greater($volume-Ref($volume, 1), 0), %d)/(Sum(Abs($volume-Ref($volume, 1)), %d)+1e-12)"
                    % (d, d)
                    for d in windows
                ]
                names += ["VSUMP%d" % d for d in windows]
            if use("VSUMN"):
                # The total volume increase / the absolute total volume changed
                # Can be derived from VSUMP by VSUMN = 1 - VSUMP
                fields += [
                    "Sum(Greater(Ref($volume, 1)-$volume, 0), %d)/(Sum(Abs($volume-Ref($volume, 1)), %d)+1e-12)"
                    % (d, d)
                    for d in windows
                ]
                names += ["VSUMN%d" % d for d in windows]
            if use("VSUMD"):
                # The diff ratio between total volume increase and total volume decrease
                # RSI indicator for volume
                fields += [
                    "(Sum(Greater($volume-Ref($volume, 1), 0), %d)-Sum(Greater(Ref($volume, 1)-$volume, 0), %d))"
                    "/(Sum(Abs($volume-Ref($volume, 1)), %d)+1e-12)" % (d, d, d)
                    for d in windows
                ]
                names += ["VSUMD%d" % d for d in windows]

        return fields, names
