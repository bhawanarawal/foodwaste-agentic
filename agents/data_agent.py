"""Data Agent — collects, cleans, enriches, and validates cafeteria data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
import holidays

logger = logging.getLogger(__name__)


class DataAgent:
    """Cleans and prepares data from sales, stock and weather sources.

    Four core functions:
        clean()        — remove duplicates, fix dates, handle missing days
        add_features() — calendar, weather, lag, rolling features (past-only)
        load_constraints() — read config.yaml
        validate()     — return warnings list
        explain_warnings() — LLM-powered plain-language explanation of warnings
    """

    def __init__(self, config_path: str = "config.yaml", llm_client=None):
        self.config_path = config_path
        self.config: dict[str, Any] = {}
        self.fix_log: list[str] = []
        self.warnings: list[str] = []
        self.llm_client = llm_client
        self.load_constraints()

    # ------------------------------------------------------------------
    # Constraint loading
    # ------------------------------------------------------------------
    def load_constraints(self) -> dict[str, Any]:
        """Read config.yaml and store as self.config."""
        path = Path(self.config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        logger.info("Loaded constraints from %s", self.config_path)
        return self.config

    # ------------------------------------------------------------------
    # Cleaning
    # ------------------------------------------------------------------
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates, fix dates, handle missing days.

        Zero on a school holiday is real; zero on a normal weekday is
        probably missing. Logs every fix.
        """
        df = df.copy()
        initial_rows = len(df)

        # Identify date column
        date_cols = [c for c in df.columns if "date" in c.lower()]
        if not date_cols:
            raise ValueError("No date column found in dataframe")
        date_col = date_cols[0]

        # Remove duplicates
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed:
            msg = f"Removed {removed} duplicate rows"
            self.fix_log.append(msg)
            logger.info(msg)

        # Fix dates
        nat_before = df[date_col].isna().sum()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        nat_after = df[date_col].isna().sum()
        dropped = nat_after - nat_before
        if dropped:
            msg = f"Dropped {dropped} rows with invalid dates"
            self.fix_log.append(msg)
            logger.warning(msg)
            df = df.dropna(subset=[date_col])

        # Sort by date
        df = df.sort_values(date_col).reset_index(drop=True)

        # Handle missing days: flag zero-demand weekdays as potentially missing
        # (Holiday zeros are treated as real — no imputation needed.)
        country = self.config.get("cafeteria", {}).get("country_code", "GB")
        holiday_set = holidays.country_holidays(country)
        df["is_holiday_flag"] = df[date_col].dt.date.apply(
            lambda d: 1 if d in holiday_set else 0
        )

        target_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ("sold", "quantity", "count", "demand", "plates"))
        ]
        if target_cols:
            target = target_cols[0]
            zero_weekdays = df[
                (df[target] == 0) & (df["is_holiday_flag"] == 0)
            ]
            if len(zero_weekdays) > 0:
                msg = (
                    f"Flagged {len(zero_weekdays)} zero-demand weekdays "
                    f"(possible missing data — review manually)"
                )
                self.fix_log.append(msg)
                logger.warning(msg)

        final_rows = len(df)
        self.fix_log.append(
            f"Cleaned {initial_rows} -> {final_rows} rows ({initial_rows - final_rows} removed)"
        )
        logger.info(self.fix_log[-1])

        return df

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------
    def add_features(
        self,
        df: pd.DataFrame,
        weather_df: pd.DataFrame | None = None,
        target_col: str | None = None,
    ) -> pd.DataFrame:
        """Add calendar, weather, lag, and rolling features.

        Lags must use only past data (shift before rolling).
        """
        df = df.copy()
        date_cols = [c for c in df.columns if "date" in c.lower()]
        if not date_cols:
            raise ValueError("No date column found")
        date_col = date_cols[0]

        # Auto-detect target column if not provided
        if target_col is None:
            candidates = [
                c for c in df.columns
                if any(k in c.lower() for k in ("sold", "quantity", "count", "demand", "plates"))
            ]
            target_col = candidates[0] if candidates else df.columns[-1]

        # Calendar features
        df["weekday"] = df[date_col].dt.dayofweek
        df["month"] = df[date_col].dt.month
        df["is_weekend"] = (df["weekday"] >= 5).astype(int)

        # Holiday features
        country = self.config.get("cafeteria", {}).get("country_code", "GB")
        holiday_set = holidays.country_holidays(country)
        df["is_holiday"] = df[date_col].dt.date.apply(
            lambda d: 1 if d in holiday_set else 0
        )
        df["day_before_holiday"] = df[date_col].dt.date.apply(
            lambda d: 1 if (d + pd.Timedelta(days=1)) in holiday_set else 0
        )
        df["day_after_holiday"] = df[date_col].dt.date.apply(
            lambda d: 1 if (d - pd.Timedelta(days=1)) in holiday_set else 0
        )

        # Weather merge (left join — past-only weather)
        if weather_df is not None:
            w = weather_df.copy()
            w_date_cols = [c for c in w.columns if "date" in c.lower()]
            if w_date_cols:
                w_date_col = w_date_cols[0]
                w[w_date_col] = pd.to_datetime(w[w_date_col])
                df = df.merge(w, left_on=date_col, right_on=w_date_col, how="left")
                self.fix_log.append(
                    f"Merged weather data ({len(w)} rows) on {w_date_col}"
                )

        # Lags (PAST ONLY — shift before any rolling)
        if "menu_item" in df.columns:
            df["lag_1"] = df.groupby("menu_item")[target_col].shift(1)
            df["lag_7"] = df.groupby("menu_item")[target_col].shift(7)
            df["rolling_7_mean"] = df.groupby("menu_item")[target_col].transform(
                lambda x: x.shift(1).rolling(7, min_periods=1).mean()
            )
        else:
            df["lag_1"] = df[target_col].shift(1)
            df["lag_7"] = df[target_col].shift(7)
            df["rolling_7_mean"] = df[target_col].shift(1).rolling(7, min_periods=1).mean()

        self.fix_log.append(
            f"Added features: weekday, month, holiday flags, weather, lag_1, lag_7, rolling_7_mean"
        )
        return df

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate(self, df: pd.DataFrame) -> list[str]:
        """Return warnings: missing weather, demand 3x above normal, negative stock."""
        self.warnings = []
        target_cols = [
            c for c in df.columns
            if any(k in c.lower() for k in ("sold", "quantity", "count", "demand", "plates"))
        ]
        target = target_cols[0] if target_cols else None

        # Missing weather
        weather_cols = [c for c in df.columns if any(k in c.lower() for k in ("temp", "rain", "weather"))]
        if weather_cols and df[weather_cols].isna().any().any():
            self.warnings.append("Missing weather values detected")

        # Demand spike (> 3x rolling mean)
        if target and "rolling_7_mean" in df.columns:
            spikes = df[df[target] > 3 * df["rolling_7_mean"]]
            if len(spikes) > 0:
                self.warnings.append(
                    f"{len(spikes)} days with demand > 3x normal rolling mean"
                )

        # Negative target values
        if target and (df[target] < 0).any():
            neg_count = int((df[target] < 0).sum())
            self.warnings.append(f"{neg_count} negative {target} values detected")

        if self.warnings:
            logger.warning("Validation warnings: %s", "; ".join(self.warnings))
        else:
            logger.info("Validation passed — no warnings")

        return self.warnings

    # ------------------------------------------------------------------
    # LLM explanation
    # ------------------------------------------------------------------
    def explain_warnings(self, llm_client=None) -> str:
        """Return a plain-language LLM explanation of the validation warnings.

        Falls back to a rule-based summary if no LLM client is available.
        """
        client = llm_client or self.llm_client
        if not self.warnings:
            return "No data validation warnings — everything looks clean."

        warning_text = "; ".join(self.warnings)
        fix_text = "; ".join(self.fix_log) if self.fix_log else "no fixes applied"

        if client and client.enabled:
            prompt = (
                "You are a cafeteria data-quality assistant. Explain these data "
                "validation warnings and cleaning fixes in plain language for a "
                "kitchen manager. Keep it short (2-3 sentences), practical, and "
                "actionable.\n\n"
                f"Warnings: {warning_text}\n"
                f"Cleaning fixes applied: {fix_text}"
            )
            return client.generate(prompt)

        # Rule-based fallback
        return (
            f"Data validation found {len(self.warnings)} issue(s): {warning_text}. "
            f"Cleaning applied: {fix_text}. Review flagged rows before planning."
        )

    # ------------------------------------------------------------------
    # Convenience: full pipeline
    # ------------------------------------------------------------------
    def prepare(self, df: pd.DataFrame, weather_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Run clean → add_features → validate in sequence."""
        df = self.clean(df)
        df = self.add_features(df, weather_df)
        self.validate(df)
        return df