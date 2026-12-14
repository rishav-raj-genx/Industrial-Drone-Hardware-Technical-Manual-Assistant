"""Assessment questions and independently PDF-checked expected values."""

from typing import TypedDict


class AssessmentCase(TypedDict):
    id: str
    question: str
    expected: str
    page: int | None
    required_terms: list[str]


CASES: list[AssessmentCase] = [
    {
        "id": "Q1",
        "question": "What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?",
        "expected": "Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (ERR_IMU_MAG_07).",
        "page": 12,
        "required_terms": [
            "Primary IMU",
            "Magnetometer Calibration Fault",
            "Compass Interference Lockout",
            "ERR_IMU_MAG_07",
        ],
    },
    {
        "id": "Q2",
        "question": "Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?",
        "expected": "[not found]",
        "page": None,
        "required_terms": [],
    },
    {
        "id": "Q3",
        "question": "At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?",
        "expected": "3.45 Volts per cell (Stage 2 forced emergency RTH).",
        "page": 29,
        "required_terms": ["3.45 Volts per cell", "Stage 2"],
    },
    {
        "id": "Q4",
        "question": "What is the maximum sustained wind speed at which the X9 is certified to operate safely?",
        "expected": "38 knots (equivalent to 70 km/h or 19.5 m/s).",
        "page": 44,
        "required_terms": ["38 knots", "70 km/h", "19.5 m/s"],
    },
    {
        "id": "Q5",
        "question": "Who is the current Chief Executive Officer of DJI Innovations?",
        "expected": "[not found]",
        "page": None,
        "required_terms": [],
    },
]
