"""
Press Release URL Configuration Loader.

Reads a JSON config file that maps (company, quarter, year) → press release URL.
The path to this config file is set via PR_URLS_CONFIG_PATH in .env (or settings).

Config file format (data/press_releases/pr_urls.json):
──────────────────────────────────────────────────────
{
  "own_company": {
    "ADM": {
      "Q1_2025": "https://...",
      "Q2_2025": "https://...",
      "Q3_2025": "https://...",
      "Q4_2025": "https://..."
    }
  },
  "competitors": {
    "Bunge": {
      "Q1_2025": "https://...",
      "Q2_2025": "https://...",
      "Q3_2025": "https://..."
    },
    "Hershey": { ... },
    "Pepsi":    { ... }
  }
}

Key convention:  "<Quarter>_<Year>"  e.g. "Q1_2025", "Q4_2025"
  Quarter is case-insensitive: "q1_2025" == "Q1_2025"

Companies in "own_company" are the companies whose PR→transcript patterns we learn.
Companies in "competitors" contribute to the analyst question retrieval pool
(their transcripts are already ingested into Azure AI Search).

IMPORTANT — Company vs Analyst Firm distinction:
  • Companies  (ADM, Hershey, Bunge, Pepsi…) have earnings calls and publish press
    releases.  Their executives answer analyst questions.
  • Analyst firms (Goldman Sachs, JPMorgan, Deutsche Bank…) are the sell-side /
    buy-side research organisations whose analysts ask questions DURING earnings calls.
  These are completely different entities and must not be confused in the code.
"""
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class PressReleaseURLConfig:
    """
    Loads and queries the press release URL config JSON.

    Usage:
        cfg = PressReleaseURLConfig.load()          # uses settings.PR_URLS_CONFIG_PATH
        url = cfg.get_url("ADM", "Q4", 2025)       # returns URL or None
        all_own = cfg.get_own_company_urls("ADM")  # returns list of (quarter, year, url)
    """

    def __init__(self, data: dict):
        self._data = data

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, config_path: Optional[str | Path] = None) -> "PressReleaseURLConfig":
        """
        Load the URL config from disk.

        Args:
            config_path: Override path. If None, reads from settings.PR_URLS_CONFIG_PATH.

        Returns:
            PressReleaseURLConfig instance.  Returns an EMPTY config (no URLs) if
            the file is missing — the pipeline degrades gracefully.
        """
        if config_path is None:
            from config.settings import get_settings
            config_path = get_settings().PR_URLS_CONFIG_PATH

        path = Path(config_path)
        if not path.exists():
            logger.info(
                "Press release URL config not found at '%s'. "
                "Add press release URLs there to enable URL-based loading.",
                path,
            )
            return cls({"own_company": {}, "competitors": {}})

        try:
            with path.open(encoding="utf-8") as fh:
                data = json.load(fh)
            logger.info(
                "Loaded press release URL config from '%s' | own=%d companies | competitors=%d companies",
                path,
                len(data.get("own_company", {})),
                len(data.get("competitors", {})),
            )
            return cls(data)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error(
                "Failed to load press release URL config from '%s': %s. "
                "Continuing without URL-based PR loading.",
                path, exc,
            )
            return cls({"own_company": {}, "competitors": {}})

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_url(
        self,
        company: str,
        quarter: str,
        year: int,
        section: Optional[str] = None,
    ) -> Optional[str]:
        """
        Return the URL for a specific company/quarter/year, or None if not found.

        Args:
            company: Company name, e.g. "ADM", "Hershey".
            quarter: Quarter label, e.g. "Q1", "Q4".
            year:    Year integer, e.g. 2025.
            section: "own_company" or "competitors". If None, searches both.

        Returns:
            URL string or None.
        """
        key = f"{quarter.upper()}_{year}"
        sections = [section] if section else ["own_company", "competitors"]

        for sec in sections:
            url = self._data.get(sec, {}).get(company, {}).get(key)
            if url:
                return url

        return None

    def get_own_company_urls(
        self,
        company: str,
        exclude_quarter: Optional[str] = None,
    ) -> list[tuple[str, int, str]]:
        """
        Return all (quarter, year, url) tuples for an own-company.

        Args:
            company:        Company name, e.g. "ADM".
            exclude_quarter: If provided, skip this quarter (e.g. "Q4" to get only Q1-Q3).

        Returns:
            Sorted list of (quarter, year, url) tuples.
        """
        company_urls = self._data.get("own_company", {}).get(company, {})
        results: list[tuple[str, int, str]] = []

        for key, url in company_urls.items():
            if not url:
                continue
            parts = key.upper().split("_")
            if len(parts) != 2:
                continue
            qtr, yr_str = parts
            try:
                yr = int(yr_str)
            except ValueError:
                continue
            if exclude_quarter and qtr.upper() == exclude_quarter.upper():
                continue
            results.append((qtr, yr, url))

        results.sort(key=lambda t: (t[1], t[0]))  # sort by year then quarter
        return results

    def get_competitor_urls(
        self,
        exclude_quarter: Optional[str] = None,
    ) -> list[tuple[str, str, int, str]]:
        """
        Return all (company, quarter, year, url) tuples for competitors.

        Args:
            exclude_quarter: If provided, skip this quarter (e.g. "Q4").

        Returns:
            Sorted list of (company, quarter, year, url) tuples.
        """
        results: list[tuple[str, str, int, str]] = []
        for company, quarter_map in self._data.get("competitors", {}).items():
            for key, url in quarter_map.items():
                if not url:
                    continue
                parts = key.upper().split("_")
                if len(parts) != 2:
                    continue
                qtr, yr_str = parts
                try:
                    yr = int(yr_str)
                except ValueError:
                    continue
                if exclude_quarter and qtr.upper() == exclude_quarter.upper():
                    continue
                results.append((company, qtr, yr, url))

        results.sort(key=lambda t: (t[0], t[2], t[1]))
        return results

    def list_own_companies(self) -> list[str]:
        """Return list of own-company names in config."""
        return list(self._data.get("own_company", {}).keys())

    def list_competitors(self) -> list[str]:
        """Return list of competitor company names in config."""
        return list(self._data.get("competitors", {}).keys())

    def is_empty(self) -> bool:
        """Return True if no URLs are configured."""
        own = self._data.get("own_company", {})
        comp = self._data.get("competitors", {})
        return not any(own.values()) and not any(comp.values())
