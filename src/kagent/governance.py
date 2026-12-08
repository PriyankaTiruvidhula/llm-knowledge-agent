"""Use case register helper for EU AI Act style documentation.

This is a documentation aid for internal notes. It is a simplified checklist, NOT legal advice and
NOT a complete implementation of the EU AI Act. A real classification needs legal review."""
from dataclasses import dataclass

# Simplified: categories commonly listed as high risk areas (employment, education, essential services, etc.)
HIGH_RISK_AREAS = {"recruiting", "employee evaluation", "education scoring", "credit scoring", "law enforcement"}
PROHIBITED_PRACTICES = {"social scoring", "subliminal manipulation"}


@dataclass
class UseCase:
    name: str
    owner: str
    purpose: str
    area: str
    uses_personal_data: bool
    external_model: bool
    data_sources: str = ""


def classify(uc: UseCase) -> str:
    if uc.area.lower() in PROHIBITED_PRACTICES:
        return "prohibited (stop, legal review)"
    if uc.area.lower() in HIGH_RISK_AREAS:
        return "high risk (legal review before any pilot)"
    if uc.uses_personal_data and uc.external_model:
        return "limited risk with data protection review (data processing agreement needed)"
    return "limited risk (short review)"


def register_entry(uc: UseCase) -> str:
    tier = classify(uc)
    notes = []
    if uc.uses_personal_data and uc.external_model:
        notes.append("Personal data goes to an external model: confirm a data processing agreement first.")
    if tier.startswith("high"):
        notes.append("Needs documented human oversight, logging and a legal review.")
    return "\n".join([
        f"## {uc.name}", "",
        f"- Owner: {uc.owner}", f"- Purpose: {uc.purpose}", f"- Area: {uc.area}",
        f"- Data sources: {uc.data_sources or 'not stated'}",
        f"- Personal data: {'yes' if uc.uses_personal_data else 'no'}",
        f"- External model: {'yes' if uc.external_model else 'no'}",
        f"- Risk tier (simplified checklist): {tier}",
        *[f"- Note: {n}" for n in notes], "",
    ])
