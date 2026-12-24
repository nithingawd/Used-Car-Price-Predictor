"""Landing page hero and scroll reveal for the live estimator."""

from pathlib import Path
from string import Template

import streamlit as st

COMPONENT_DIR = Path(__file__).parent
FEATURED_CARS = (
    ("panamera", "Porsche Panamera"),
    ("bmw", "BMW 3 Series"),
    ("cooper", "Mini Cooper"),
)


def showroom_hero() -> None:
    """Show the featured cars and the introduction to the scroll reveal."""
    st.html(COMPONENT_DIR / "showroom.css")
    slides = "".join(
        f"<figure{' hidden' if index else ''}>"
        f'<img src="app/static/{slug}.webp" alt="{name} in side profile" '
        f'width="1100" height="440"><figcaption>{name}</figcaption></figure>'
        for index, (slug, name) in enumerate(FEATURED_CARS)
    )
    template = Template((COMPONENT_DIR / "showroom.html").read_text(encoding="utf-8"))
    st.html(template.substitute(slides=slides))
