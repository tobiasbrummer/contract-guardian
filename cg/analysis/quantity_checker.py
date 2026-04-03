"""
Robust quantity/number checking with comprehensive German regex patterns.

Detects and compares numerical values including:
- German number formats (1.000,50 vs 1,000.50)
- Dates (01.01.2024, Januar 2024, 1. Januar 2024)
- Percentages (50%, 50 Prozent)
- Currencies (100 Euro, 100 EUR, 100 EUR, 100,- EUR)
- Time periods (30 Tage, 3 Monate, 2 Jahre, 6 Wochen)
- Ordinals (erste, zweite, 1., 2.)
- Written numbers (hundert, tausend, Million)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cg.models.evidence import EvidenceItem, QuantityFindings

if TYPE_CHECKING:
    from cg.models.document import SentenceInfo

logger = logging.getLogger(__name__)


@dataclass
class ExtractedQuantity:
    """A single extracted quantity with normalized value."""

    surface: str  # Original text
    value: float  # Normalized numeric value
    unit: str  # Unit type (euro, day, percent, year, etc.)
    quantity_type: str  # Type: number, date, currency, duration, percent


# German number words to values
GERMAN_NUMBER_WORDS = {
    "null": 0, "ein": 1, "eine": 1, "einer": 1, "eines": 1, "einem": 1,
    "zwei": 2, "drei": 3, "vier": 4, "funf": 5, "sechs": 6,
    "sieben": 7, "acht": 8, "neun": 9, "zehn": 10,
    "elf": 11, "zwolf": 12, "dreizehn": 13, "vierzehn": 14, "funfzehn": 15,
    "sechzehn": 16, "siebzehn": 17, "achtzehn": 18, "neunzehn": 19,
    "zwanzig": 20, "dreissig": 30, "vierzig": 40, "funfzig": 50,
    "sechzig": 60, "siebzig": 70, "achtzig": 80, "neunzig": 90,
    "hundert": 100, "tausend": 1000,
    "million": 1_000_000, "millionen": 1_000_000,
    "milliarde": 1_000_000_000, "milliarden": 1_000_000_000,
}

# German ordinals
GERMAN_ORDINALS = {
    "erste": 1, "erster": 1, "ersten": 1, "erstem": 1,
    "zweite": 2, "zweiter": 2, "zweiten": 2, "zweitem": 2,
    "dritte": 3, "dritter": 3, "dritten": 3, "drittem": 3,
    "vierte": 4, "funfte": 5, "sechste": 6, "siebte": 7, "achte": 8,
    "neunte": 9, "zehnte": 10, "elfte": 11, "zwolfte": 12,
}

# German month names
GERMAN_MONTHS = {
    "januar": 1, "februar": 2, "marz": 3, "april": 4,
    "mai": 5, "juni": 6, "juli": 7, "august": 8,
    "september": 9, "oktober": 10, "november": 11, "dezember": 12,
}

# Time unit normalization (to days for comparison)
TIME_UNITS_TO_DAYS = {
    "tag": 1, "tage": 1, "tagen": 1,
    "woche": 7, "wochen": 7,
    "monat": 30, "monate": 30, "monaten": 30,
    "jahr": 365, "jahre": 365, "jahren": 365,
    "quartal": 90, "quartale": 90,
    "stunde": 1/24, "stunden": 1/24,
    "minute": 1/1440, "minuten": 1/1440,
}

# Currency symbols and names
CURRENCIES = {
    "euro": "EUR", "eur": "EUR", "EUR": "EUR",
    "dollar": "USD", "usd": "USD", "USD": "USD",
    "franken": "CHF", "chf": "CHF", "CHF": "CHF",
    "pfund": "GBP", "gbp": "GBP", "GBP": "GBP",
}


class QuantityChecker:
    """
    Robust quantity checking with comprehensive German patterns.

    Extracts and compares numerical quantities using regex patterns
    optimized for German contract language.
    """

    def __init__(self, min_change_threshold: float = 0.05) -> None:
        """
        Initialize quantity checker.

        Args:
            min_change_threshold: Minimum relative change to report (0.05 = 5%)
        """
        self.min_change_threshold = min_change_threshold
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Compile all regex patterns for efficiency."""

        # German decimal: 1.234,56 or 1234,56
        self._german_decimal = re.compile(
            r'\b(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:,\d+)?)\b'
        )

        # Date patterns
        self._date_dmy = re.compile(
            r'\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b'
        )
        self._date_month_year = re.compile(
            r'\b(januar|februar|marz|april|mai|juni|juli|august|september|oktober|november|dezember)\s+(\d{4})\b',
            re.IGNORECASE
        )
        self._date_day_month_year = re.compile(
            r'\b(\d{1,2})\.\s*(januar|februar|marz|april|mai|juni|juli|august|september|oktober|november|dezember)\s+(\d{4})\b',
            re.IGNORECASE
        )

        # Year alone (4 digits starting with 19 or 20)
        self._year = re.compile(r'\b((?:19|20)\d{2})\b')

        # Currency patterns
        self._currency_prefix = re.compile(
            r'\b(EUR|USD|CHF|GBP)\s*(\d{1,3}(?:\.\d{3})*(?:,\d{2})?|\d+(?:,\d{2})?)\b',
            re.IGNORECASE
        )
        self._currency_suffix = re.compile(
            r'\b(\d{1,3}(?:\.\d{3})*(?:,\d{2})?|\d+(?:,\d{2})?)\s*(?:,-\s*)?(EUR|Euro|USD|Dollar|CHF|Franken|GBP|Pfund|€|\$)\b',
            re.IGNORECASE
        )

        # Percentage
        self._percent = re.compile(
            r'\b(\d{1,3}(?:,\d+)?)\s*(%|Prozent|prozent|v\.?\s*H\.?)\b',
            re.IGNORECASE
        )

        # Duration with time unit
        self._duration = re.compile(
            r'\b(\d+)\s*(Tag|Tage|Tagen|Woche|Wochen|Monat|Monate|Monaten|Jahr|Jahre|Jahren|Quartal|Quartale|Stunde|Stunden|Minute|Minuten)\b',
            re.IGNORECASE
        )

        # Ordinal numbers (1., 2., etc.)
        self._ordinal_numeric = re.compile(r'\b(\d+)\.\s*(?=[A-Z]|$)')

        # Written numbers
        number_words = '|'.join(GERMAN_NUMBER_WORDS.keys())
        self._written_number = re.compile(
            rf'\b({number_words})\b',
            re.IGNORECASE
        )

        # Written ordinals
        ordinal_words = '|'.join(GERMAN_ORDINALS.keys())
        self._written_ordinal = re.compile(
            rf'\b({ordinal_words})\b',
            re.IGNORECASE
        )

    def extract_quantities(self, text: str) -> list[ExtractedQuantity]:
        """
        Extract all quantities from text.

        Args:
            text: Text to analyze

        Returns:
            List of ExtractedQuantity objects
        """
        quantities: list[ExtractedQuantity] = []
        used_spans: set[tuple[int, int]] = set()

        def add_if_new(q: ExtractedQuantity, start: int, end: int) -> None:
            """Add quantity if span not already used."""
            span = (start, end)
            # Check for overlap with existing spans
            for used_start, used_end in used_spans:
                if start < used_end and end > used_start:
                    return  # Overlapping span
            used_spans.add(span)
            quantities.append(q)

        # 1. Dates (most specific first)
        for m in self._date_day_month_year.finditer(text):
            day, month_name, year = m.groups()
            month = GERMAN_MONTHS.get(month_name.lower(), 1)
            # Convert to sortable date value: YYYYMMDD
            value = int(year) * 10000 + month * 100 + int(day)
            add_if_new(
                ExtractedQuantity(m.group(0), value, "date", "date"),
                m.start(), m.end()
            )

        for m in self._date_month_year.finditer(text):
            month_name, year = m.groups()
            month = GERMAN_MONTHS.get(month_name.lower(), 1)
            value = int(year) * 10000 + month * 100
            add_if_new(
                ExtractedQuantity(m.group(0), value, "date", "date"),
                m.start(), m.end()
            )

        for m in self._date_dmy.finditer(text):
            day, month, year = m.groups()
            year_int = int(year)
            if year_int < 100:
                year_int += 2000 if year_int < 50 else 1900
            value = year_int * 10000 + int(month) * 100 + int(day)
            add_if_new(
                ExtractedQuantity(m.group(0), value, "date", "date"),
                m.start(), m.end()
            )

        # 2. Currency
        for m in self._currency_prefix.finditer(text):
            currency, amount = m.groups()
            value = self._parse_german_number(amount)
            unit = CURRENCIES.get(currency.upper(), currency.upper())
            add_if_new(
                ExtractedQuantity(m.group(0), value, unit, "currency"),
                m.start(), m.end()
            )

        for m in self._currency_suffix.finditer(text):
            amount, currency = m.groups()
            value = self._parse_german_number(amount)
            # Handle symbol currencies
            if currency == "€":
                unit = "EUR"
            elif currency == "$":
                unit = "USD"
            else:
                unit = CURRENCIES.get(currency.lower(), currency.upper())
            add_if_new(
                ExtractedQuantity(m.group(0), value, unit, "currency"),
                m.start(), m.end()
            )

        # 3. Percentages
        for m in self._percent.finditer(text):
            amount = m.group(1)
            value = self._parse_german_number(amount)
            add_if_new(
                ExtractedQuantity(m.group(0), value, "percent", "percent"),
                m.start(), m.end()
            )

        # 4. Durations
        for m in self._duration.finditer(text):
            amount, unit = m.groups()
            value = float(amount)
            unit_lower = unit.lower()
            # Normalize to days for comparison
            days_multiplier = TIME_UNITS_TO_DAYS.get(unit_lower, 1)
            normalized_value = value * days_multiplier
            add_if_new(
                ExtractedQuantity(m.group(0), normalized_value, "days", "duration"),
                m.start(), m.end()
            )

        # 5. Years (standalone)
        for m in self._year.finditer(text):
            year = m.group(1)
            # Check if this span is already part of a date
            span = (m.start(), m.end())
            if any(s[0] <= span[0] and s[1] >= span[1] for s in used_spans):
                continue
            add_if_new(
                ExtractedQuantity(year, float(year), "year", "year"),
                m.start(), m.end()
            )

        # 6. Written ordinals
        for m in self._written_ordinal.finditer(text):
            word = m.group(1).lower()
            value = GERMAN_ORDINALS.get(word, 0)
            if value:
                add_if_new(
                    ExtractedQuantity(m.group(0), float(value), "ordinal", "ordinal"),
                    m.start(), m.end()
                )

        # 7. Written numbers
        for m in self._written_number.finditer(text):
            word = m.group(1).lower()
            # Skip if it's also an ordinal
            if word in GERMAN_ORDINALS:
                continue
            value = GERMAN_NUMBER_WORDS.get(word, 0)
            if value:
                add_if_new(
                    ExtractedQuantity(m.group(0), float(value), "number", "number"),
                    m.start(), m.end()
                )

        # 8. Plain numbers (last, catches remaining)
        for m in self._german_decimal.finditer(text):
            span = (m.start(), m.end())
            if any(s[0] <= span[0] and s[1] >= span[1] for s in used_spans):
                continue
            num_str = m.group(1)
            value = self._parse_german_number(num_str)
            add_if_new(
                ExtractedQuantity(num_str, value, "number", "number"),
                m.start(), m.end()
            )

        return quantities

    def _parse_german_number(self, s: str) -> float:
        """Parse German number format (1.234,56) to float."""
        # Remove thousand separators (dots)
        s = s.replace(".", "")
        # Convert decimal comma to dot
        s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return 0.0

    def check(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> list[EvidenceItem]:
        """
        Check for quantity changes between sentences.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            List of EvidenceItem for detected changes
        """
        findings = self.check_structured(sent_old, sent_new)
        results: list[EvidenceItem] = []

        for old_s, new_s, rel in findings.changed:
            direction = "erhoht" if rel > 0 else "verringert"
            results.append(
                EvidenceItem(
                    source="quantity",
                    signal="quantity_changed",
                    value=min(abs(rel), 1.0),
                    details=f"{old_s} -> {new_s} ({direction} um {abs(rel)*100:.0f}%)",
                )
            )

        for s, v, u in findings.removed:
            results.append(
                EvidenceItem(
                    source="quantity",
                    signal="quantity_missing",
                    value=1.0,
                    details=f"Entfernt: {s}",
                )
            )

        for s, v, u in findings.added:
            results.append(
                EvidenceItem(
                    source="quantity",
                    signal="quantity_added",
                    value=1.0,
                    details=f"Hinzugefugt: {s}",
                )
            )

        return results

    def check_structured(
        self, sent_old: SentenceInfo, sent_new: SentenceInfo
    ) -> QuantityFindings:
        """
        Check for quantity changes and return structured findings.

        Args:
            sent_old: Original sentence
            sent_new: Modified sentence

        Returns:
            QuantityFindings with all detected changes
        """
        findings = QuantityFindings()

        old_qs = self.extract_quantities(sent_old.text)
        new_qs = self.extract_quantities(sent_new.text)

        # Convert to tuple format for QuantityFindings
        findings.quantities_old = [(q.surface, q.value, q.unit) for q in old_qs]
        findings.quantities_new = [(q.surface, q.value, q.unit) for q in new_qs]

        # Match quantities by type and unit
        matched_new: set[int] = set()

        for old_q in old_qs:
            best_match_idx = None
            best_match_score = 0.0

            for i, new_q in enumerate(new_qs):
                if i in matched_new:
                    continue

                # Must be same type and unit
                if old_q.quantity_type != new_q.quantity_type:
                    continue
                if old_q.unit != new_q.unit:
                    continue

                # Prefer exact surface match
                if old_q.surface == new_q.surface:
                    best_match_idx = i
                    best_match_score = 1.0
                    break

                # Otherwise match by value similarity
                if old_q.value == 0 and new_q.value == 0:
                    score = 1.0
                elif old_q.value == 0 or new_q.value == 0:
                    score = 0.0
                else:
                    ratio = min(old_q.value, new_q.value) / max(old_q.value, new_q.value)
                    score = ratio

                if score > best_match_score:
                    best_match_score = score
                    best_match_idx = i

            if best_match_idx is not None:
                matched_new.add(best_match_idx)
                new_q = new_qs[best_match_idx]

                # Check for value change
                if old_q.value != new_q.value:
                    if old_q.value != 0:
                        rel_change = (new_q.value - old_q.value) / abs(old_q.value)
                    else:
                        rel_change = 1.0 if new_q.value > 0 else -1.0

                    if abs(rel_change) >= self.min_change_threshold:
                        findings.changed.append((old_q.surface, new_q.surface, rel_change))
            else:
                # No match found - quantity was removed
                findings.removed.append((old_q.surface, old_q.value, old_q.unit))

        # Any unmatched new quantities were added
        for i, new_q in enumerate(new_qs):
            if i not in matched_new:
                findings.added.append((new_q.surface, new_q.value, new_q.unit))

        return findings
