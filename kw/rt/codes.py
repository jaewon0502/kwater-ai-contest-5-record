"""Official hazard codes (competition rules: 출력 형식 > 위험 유형 코드).

Inference-safe: standard library only. Shipped inside the submission ZIP.
"""

ALL_CODES = (
    "fall_height",
    "slip_trip",
    "caught_in_machine",
    "struck_by_lifting",
    "electrical_energy",
    "drowning_inundation",
    "fire_explosion",
    "confined_space",
    "chemical_exposure",
    "thermal_weather",
    "other",
)

# One training photo each. Excluded from training targets and from output by default
# (plan section 6): predicting a code that is absent from the evaluation set adds an F1=0 term.
RARE_CODES = ("confined_space", "drowning_inundation", "thermal_weather")

MAJOR_CODES = tuple(c for c in ALL_CODES if c not in RARE_CODES)

KOREAN_NAME = {
    "fall_height": "높이차 추락",
    "slip_trip": "같은 높이에서 미끄러짐·걸림",
    "caught_in_machine": "기계·설비 끼임·감김",
    "struck_by_lifting": "낙하·비래·인양물 맞음",
    "electrical_energy": "감전",
    "drowning_inundation": "물에 빠짐·침수",
    "fire_explosion": "화재·폭발·압력 파열",
    "confined_space": "밀폐공간 진입",
    "chemical_exposure": "유해물질 누출·접촉·흡입",
    "thermal_weather": "고온·저온·기상 노출",
    "other": "기타 관측 위험",
}

# Internal names emitted by the organiser's baseline adapter -> official codes.
# Lets the same post-processor handle raw baseline outputs (D1 measurement).
BASELINE_ALIASES = {
    "struck_crushed": "struck_by_lifting",
    "collision_contact": "other",
    "fire_thermal": "fire_explosion",
    "hazardous_exposure": "chemical_exposure",
}


def active_codes(include_rare=False):
    """Codes that may appear in training targets and in output."""
    return ALL_CODES if include_rare else MAJOR_CODES


def canonical(code):
    """Map a raw model token to an official code, or None if it is not a known code."""
    if not isinstance(code, str):
        return None
    key = code.strip().strip("\"'`").lower()
    key = BASELINE_ALIASES.get(key, key)
    return key if key in ALL_CODES else None
