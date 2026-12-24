"""Landing page hero and scroll reveal for the live estimator."""

from pathlib import Path
from string import Template

import streamlit as st

COMPONENT_DIR = Path(__file__).parent
FEATURED_CARS = (
    ("panamera", "Porsche", "Panamera", "Porsche Panamera"),
    ("bmw", "Bmw", "3", "BMW 3 Series"),
    ("cooper", "Mini", "Cooper", "Mini Cooper"),
    ("wrangler", "Jeep", "Wrangler", "Jeep Wrangler"),
    ("i20", "Hyundai", "I20", "Hyundai i20"),
    ("fortuner", "Toyota", "Fortuner", "Toyota Fortuner"),
    ("polo", "Volkswagen", "Polo", "Volkswagen Polo"),
    ("eclass", "Mercedes-Benz", "E-Class", "Mercedes-Benz E-Class"),
    ("harrier", "Tata", "Harrier", "Tata Harrier"),
    ("fpace", "Jaguar", "F-Pace", "Jaguar F-Pace"),
    ("seltos", "Kia", "Seltos", "Kia Seltos"),
    ("xc90", "Volvo", "Xc90", "Volvo XC90"),
)


def showroom_hero() -> None:
    """Show the featured cars and link to the live estimator."""
    st.html(COMPONENT_DIR / "showroom.css")
    slides = "".join(
        f"<figure{' hidden' if index else ''}>"
        f'<img src="app/static/{slug}.webp" alt="{name} in side profile" '
        f'width="1100" height="440"><figcaption>{name}</figcaption></figure>'
        for index, (slug, _, _, name) in enumerate(FEATURED_CARS)
    )
    template = Template((COMPONENT_DIR / "showroom.html").read_text(encoding="utf-8"))
    st.html(template.substitute(slides=slides))
