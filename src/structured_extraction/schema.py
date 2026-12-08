"""The output schema: one list of verbatim entity strings per Few-NERD coarse type."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# Few-NERD coarse types, with the fine-grained types each one covers (used to describe the task to the model).
DESCRIPTIONS: dict[str, str] = {
    "person": "people: actors, architects, artists, athletes, authors, directors, politicians, scholars, soldiers",
    "organization": "companies, schools and universities, government bodies, media, political parties, "
    "religious groups, sports leagues and teams",
    "location": "countries, cities and regions, bodies of water, islands, mountains, parks, roads and railways",
    "building": "airports, hospitals, hotels, libraries, restaurants, sports facilities, theaters",
    "art": "broadcast programs, films, music, paintings, written works",
    "product": "airplanes, cars, food, games, ships, software, trains, weapons",
    "event": "battles and wars, disasters, elections, protests, sports events",
    "other": "astronomical objects, awards, biological and chemical things, currencies, diseases, educational "
    "degrees, gods, languages, laws, living things, medical terms",
}
ENTITY_TYPES: tuple[str, ...] = tuple(DESCRIPTIONS)


def _field(name: str):  # type: ignore[no-untyped-def]
    return Field(default_factory=list, description=DESCRIPTIONS[name])


class Entities(BaseModel):
    """Entities mentioned in a text, copied verbatim, grouped by type. Unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")

    person: list[str] = _field("person")
    organization: list[str] = _field("organization")
    location: list[str] = _field("location")
    building: list[str] = _field("building")
    art: list[str] = _field("art")
    product: list[str] = _field("product")
    event: list[str] = _field("event")
    other: list[str] = _field("other")

    def by_type(self) -> dict[str, list[str]]:
        return {t: list(getattr(self, t)) for t in ENTITY_TYPES}
