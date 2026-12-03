#!/usr/bin/env python3
"""Nemotron-Personas Builder CLI (zero external dependencies, Python 3.9+).

Reproducible toolkit for building demographically grounded synthetic persona
datasets aligned with NVIDIA NeMo Data Designer:
  - init          Scaffold a locale workspace (sv-SE, nb-NO, or custom)
  - sample        Deterministically sample statistically coherent demographic seeds
  - emit-pipeline Emit a runnable NeMo Data Designer Python pipeline (core + optional extensions)
  - audit         Audit statistical coherence, name realism, drift, translationese & PII
  - vibe-pack     Build a blind native-speaker HTML + Markdown model evaluation pack
  - rl-export     Export persona + OCEAN user-simulator seeds for RL rollouts
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import math
import pathlib
import random
import re
import sys
import unicodedata
from typing import Any

REFERENCE_YEAR = 2026

OCEAN_TRAITS = (
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
)
OCEAN_LEVELS = ("low", "medium", "high")

# ---------------------------------------------------------------------------
# Built-in Starter Locale Presets (SCB-inspired sv-SE, SSB-inspired nb-NO)
# Replace or expand in configs/locale.json with full PxWeb API exports.
# ---------------------------------------------------------------------------

BUILTIN_LOCALES: dict[str, dict[str, Any]] = {
    "sv-SE": {
        "locale": "sv-SE",
        "country": "Sweden",
        "language": "Swedish",
        "source": "SCB (Statistics Sweden) starter distribution — replace with full PxWeb tables for production",
        "license": "CC0 / Open Government Data",
        "reference_year": REFERENCE_YEAR,
        "sex_weights": {"female": 0.497, "male": 0.503},
        "age_bands": [
            {"label": "18-24", "min": 18, "max": 24, "weight": 0.105},
            {"label": "25-34", "min": 25, "max": 34, "weight": 0.165},
            {"label": "35-44", "min": 35, "max": 44, "weight": 0.160},
            {"label": "45-54", "min": 45, "max": 54, "weight": 0.155},
            {"label": "55-64", "min": 55, "max": 64, "weight": 0.145},
            {"label": "65-74", "min": 65, "max": 74, "weight": 0.140},
            {"label": "75-89", "min": 75, "max": 89, "weight": 0.130},
        ],
        "municipalities": [
            {"name": "Stockholm", "region": "Stockholms län", "weight": 0.185, "urban_tier": "metro"},
            {"name": "Göteborg", "region": "Västra Götalands län", "weight": 0.115, "urban_tier": "metro"},
            {"name": "Malmö", "region": "Skåne län", "weight": 0.072, "urban_tier": "metro"},
            {"name": "Uppsala", "region": "Uppsala län", "weight": 0.050, "urban_tier": "large_city"},
            {"name": "Linköping", "region": "Östergötlands län", "weight": 0.038, "urban_tier": "large_city"},
            {"name": "Västerås", "region": "Västmanlands län", "weight": 0.036, "urban_tier": "large_city"},
            {"name": "Örebro", "region": "Örebro län", "weight": 0.036, "urban_tier": "large_city"},
            {"name": "Helsingborg", "region": "Skåne län", "weight": 0.034, "urban_tier": "large_city"},
            {"name": "Norrköping", "region": "Östergötlands län", "weight": 0.032, "urban_tier": "large_city"},
            {"name": "Jönköping", "region": "Jönköpings län", "weight": 0.032, "urban_tier": "large_city"},
            {"name": "Umeå", "region": "Västerbottens län", "weight": 0.030, "urban_tier": "large_city"},
            {"name": "Lund", "region": "Skåne län", "weight": 0.029, "urban_tier": "large_city"},
            {"name": "Borås", "region": "Västra Götalands län", "weight": 0.026, "urban_tier": "medium_city"},
            {"name": "Gävle", "region": "Gävleborgs län", "weight": 0.024, "urban_tier": "medium_city"},
            {"name": "Sundsvall", "region": "Västernorrlands län", "weight": 0.023, "urban_tier": "medium_city"},
            {"name": "Karlstad", "region": "Värmlands län", "weight": 0.022, "urban_tier": "medium_city"},
            {"name": "Växjö", "region": "Kronobergs län", "weight": 0.022, "urban_tier": "medium_city"},
            {"name": "Luleå", "region": "Norrbottens län", "weight": 0.019, "urban_tier": "medium_city"},
            {"name": "Östersund", "region": "Jämtlands län", "weight": 0.016, "urban_tier": "town"},
            {"name": "Kalmar", "region": "Kalmar län", "weight": 0.017, "urban_tier": "town"},
            {"name": "Falun", "region": "Dalarnas län", "weight": 0.015, "urban_tier": "town"},
            {"name": "Skellefteå", "region": "Västerbottens län", "weight": 0.017, "urban_tier": "town"},
            {"name": "Visby (Gotland)", "region": "Gotlands län", "weight": 0.014, "urban_tier": "town"},
            {"name": "Kiruna", "region": "Norrbottens län", "weight": 0.008, "urban_tier": "rural"},
            {"name": "Mora", "region": "Dalarnas län", "weight": 0.009, "urban_tier": "rural"},
            {"name": "Åre", "region": "Jämtlands län", "weight": 0.006, "urban_tier": "rural"},
            {"name": "Simrishamn", "region": "Skåne län", "weight": 0.008, "urban_tier": "rural"},
            {"name": "Arvika", "region": "Värmlands län", "weight": 0.010, "urban_tier": "rural"},
            {"name": "Strängnäs", "region": "Södermanlands län", "weight": 0.014, "urban_tier": "town"},
            {"name": "Nyköping", "region": "Södermanlands län", "weight": 0.016, "urban_tier": "town"},
            {"name": "Eskilstuna", "region": "Södermanlands län", "weight": 0.025, "urban_tier": "medium_city"},
        ],
        "education_levels": [
            {"name": "Förgymnasial utbildning", "rank": 0},
            {"name": "Gymnasial utbildning", "rank": 1},
            {"name": "Eftergymnasial utbildning kortare än 3 år", "rank": 2},
            {"name": "Eftergymnasial utbildning 3 år eller längre", "rank": 3},
            {"name": "Forskarutbildning", "rank": 4},
        ],
        "education_by_age_band": {
            "18-24": [0.10, 0.58, 0.22, 0.10, 0.00],
            "25-34": [0.07, 0.34, 0.17, 0.40, 0.02],
            "35-44": [0.08, 0.34, 0.16, 0.39, 0.03],
            "45-54": [0.09, 0.40, 0.16, 0.32, 0.03],
            "55-64": [0.12, 0.45, 0.16, 0.25, 0.02],
            "65-74": [0.20, 0.44, 0.14, 0.20, 0.02],
            "75-89": [0.34, 0.39, 0.11, 0.15, 0.01],
        },
        "marital_by_age_band": {
            "18-24": {"ogift": 0.84, "sambo": 0.14, "gift": 0.02, "skild": 0.00, "änka/änkling": 0.00},
            "25-34": {"ogift": 0.38, "sambo": 0.36, "gift": 0.23, "skild": 0.03, "änka/änkling": 0.00},
            "35-44": {"ogift": 0.20, "sambo": 0.26, "gift": 0.44, "skild": 0.10, "änka/änkling": 0.00},
            "45-54": {"ogift": 0.16, "sambo": 0.18, "gift": 0.49, "skild": 0.16, "änka/änkling": 0.01},
            "55-64": {"ogift": 0.14, "sambo": 0.14, "gift": 0.51, "skild": 0.18, "änka/änkling": 0.03},
            "65-74": {"ogift": 0.10, "sambo": 0.10, "gift": 0.52, "skild": 0.18, "änka/änkling": 0.10},
            "75-89": {"ogift": 0.07, "sambo": 0.05, "gift": 0.40, "skild": 0.14, "änka/änkling": 0.34},
        },
        "names": {
            "female": {
                "pre_1960": [
                    "Birgitta", "Margareta", "Elisabeth", "Ingrid", "Kerstin", "Eva",
                    "Gunilla", "Marianne", "Barbro", "Ulla", "Anita", "Siv",
                    "Gerd", "Britt", "Berit", "Monika", "Agneta", "Ingegärd",
                ],
                "1960_1989": [
                    "Anna", "Maria", "Karin", "Kristina", "Lena", "Helena",
                    "Johanna", "Sofia", "Linda", "Camilla", "Malin", "Sara",
                    "Åsa", "Annika", "Susanne", "Pernilla", "Jenny", "Therese",
                    "Hanna", "Elin", "Frida", "Emma", "Lina", "Amina", "Fatima",
                ],
                "1990_plus": [
                    "Maja", "Alice", "Astrid", "Ella", "Wilma", "Ebba",
                    "Klara", "Linnea", "Alva", "Freja", "Alma", "Elsa",
                    "Julia", "Moa", "Nora", "Saga", "Olivia", "Selma",
                    "Ida", "Tilde", "Lilly", "Yasmin", "Leila", "Nadia",
                ],
            },
            "male": {
                "pre_1960": [
                    "Lars", "Bengt", "Göran", "Jan", "Sven", "Gunnar",
                    "Bo", "Hans", "Per", "Kjell", "Lennart", "Rolf",
                    "Åke", "Leif", "Björn", "Ove", "Stig", "Mats",
                ],
                "1960_1989": [
                    "Anders", "Johan", "Mikael", "Peter", "Thomas", "Fredrik",
                    "Daniel", "Henrik", "Magnus", "Martin", "Stefan", "Niklas",
                    "Jonas", "Patrik", "Christian", "Andreas", "Tobias", "Mattias",
                    "Erik", "Marcus", "Joakim", "Ali", "Mohammed", "David",
                ],
                "1990_plus": [
                    "Lucas", "William", "Oscar", "Liam", "Hugo", "Elias",
                    "Filip", "Viktor", "Alexander", "Emil", "Oliver", "Isak",
                    "Anton", "Gustav", "Noah", "Axel", "Albin", "Arvid",
                    "Leo", "Adam", "Ludvig", "Omar", "Amir", "Sam",
                ],
            },
            "surnames": [
                "Andersson", "Johansson", "Karlsson", "Nilsson", "Eriksson", "Larsson",
                "Olsson", "Persson", "Svensson", "Gustafsson", "Pettersson", "Jonsson",
                "Jansson", "Hansson", "Bengtsson", "Jönsson", "Lindberg", "Jakobsson",
                "Magnusson", "Lindström", "Lindqvist", "Lindgren", "Berg", "Axelsson",
                "Bergström", "Lundberg", "Lind", "Lundgren", "Lundqvist", "Mattsson",
                "Berglund", "Fredriksson", "Sandberg", "Henriksson", "Forsberg", "Sjöberg",
                "Wallin", "Engström", "Eklund", "Danielsson", "Håkansson", "Holm",
                "Nyström", "Holmberg", "Björk", "Ekström", "Ali", "Hassan",
                "Lindholm", "Norberg", "Sundström", "Wikström", "Åström", "Hedlund",
            ],
        },
        "occupations": [
            {"title": "Undersköterska", "code": "5321", "weight": 0.085, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "vård"},
            {"title": "Grundskollärare", "code": "2341", "weight": 0.065, "min_age": 23, "max_age": 67, "min_edu": 3, "sector": "utbildning"},
            {"title": "Mjukvaruutvecklare", "code": "2512", "weight": 0.065, "min_age": 21, "max_age": 67, "min_edu": 2, "sector": "tech"},
            {"title": "Sjuksköterska", "code": "2221", "weight": 0.060, "min_age": 22, "max_age": 67, "min_edu": 3, "sector": "vård"},
            {"title": "Butikssäljare", "code": "5223", "weight": 0.065, "min_age": 18, "max_age": 67, "min_edu": 0, "sector": "handel"},
            {"title": "Lager- och terminalarbetare", "code": "4322", "weight": 0.055, "min_age": 18, "max_age": 67, "min_edu": 0, "sector": "logistik"},
            {"title": "Barnskötare", "code": "5311", "weight": 0.048, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "utbildning"},
            {"title": "Redovisningsekonom", "code": "3312", "weight": 0.045, "min_age": 22, "max_age": 67, "min_edu": 2, "sector": "ekonomi"},
            {"title": "Snickare", "code": "7112", "weight": 0.045, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "bygg"},
            {"title": "Elektriker", "code": "7411", "weight": 0.040, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "bygg"},
            {"title": "Lastbilsförare", "code": "8332", "weight": 0.042, "min_age": 21, "max_age": 67, "min_edu": 1, "sector": "transport"},
            {"title": "Kundtjänstmedarbetare", "code": "4222", "weight": 0.042, "min_age": 18, "max_age": 67, "min_edu": 1, "sector": "service"},
            {"title": "Civilingenjör inom maskinteknik", "code": "2144", "weight": 0.038, "min_age": 24, "max_age": 67, "min_edu": 3, "sector": "industri"},
            {"title": "Handläggare inom offentlig förvaltning", "code": "3359", "weight": 0.045, "min_age": 23, "max_age": 67, "min_edu": 2, "sector": "offentlig"},
            {"title": "Kock", "code": "5120", "weight": 0.035, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "restaurang"},
            {"title": "Förskollärare", "code": "2342", "weight": 0.045, "min_age": 22, "max_age": 67, "min_edu": 3, "sector": "utbildning"},
            {"title": "Projektledare inom bygg", "code": "1323", "weight": 0.028, "min_age": 27, "max_age": 67, "min_edu": 2, "sector": "bygg"},
            {"title": "Industrioperatör", "code": "8111", "weight": 0.045, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "industri"},
            {"title": "Läkare", "code": "2211", "weight": 0.022, "min_age": 27, "max_age": 69, "min_edu": 3, "sector": "vård"},
            {"title": "Jurist", "code": "2611", "weight": 0.020, "min_age": 25, "max_age": 67, "min_edu": 3, "sector": "juridik"},
            {"title": "Forskare", "code": "2310", "weight": 0.018, "min_age": 28, "max_age": 69, "min_edu": 4, "sector": "akademia"},
            {"title": "Fastighetsskötare", "code": "5153", "weight": 0.030, "min_age": 20, "max_age": 67, "min_edu": 1, "sector": "fastighet"},
            {"title": "Frisör", "code": "5141", "weight": 0.022, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "service"},
            {"title": "Polis", "code": "3361", "weight": 0.020, "min_age": 22, "max_age": 65, "min_edu": 2, "sector": "offentlig"},
        ],
        "constraints": {
            "min_working_age": 18,
            "typical_retirement_age": 66,
            "translationese_markers": [
                "bekväm boendestatus",
                "navigera utmaningar",
                "passionerad om",
                "i hjärtat av",
                "balanserar arbete och fritid",
                "en livslång lärande",
                "brinner för att göra skillnad",
            ],
        },
    },
    "nb-NO": {
        "locale": "nb-NO",
        "country": "Norway",
        "language": "Norwegian (Bokmål)",
        "source": "SSB (Statistics Norway) starter distribution — replace with full PxWeb tables for production",
        "license": "NLOD (Norwegian Licence for Open Government Data)",
        "reference_year": REFERENCE_YEAR,
        "sex_weights": {"female": 0.495, "male": 0.505},
        "age_bands": [
            {"label": "18-24", "min": 18, "max": 24, "weight": 0.108},
            {"label": "25-34", "min": 25, "max": 34, "weight": 0.170},
            {"label": "35-44", "min": 35, "max": 44, "weight": 0.165},
            {"label": "45-54", "min": 45, "max": 54, "weight": 0.162},
            {"label": "55-64", "min": 55, "max": 64, "weight": 0.148},
            {"label": "65-74", "min": 65, "max": 74, "weight": 0.132},
            {"label": "75-89", "min": 75, "max": 89, "weight": 0.115},
        ],
        "municipalities": [
            {"name": "Oslo", "region": "Oslo", "weight": 0.240, "urban_tier": "metro"},
            {"name": "Bergen", "region": "Vestland", "weight": 0.115, "urban_tier": "metro"},
            {"name": "Trondheim", "region": "Trøndelag", "weight": 0.088, "urban_tier": "large_city"},
            {"name": "Stavanger", "region": "Rogaland", "weight": 0.068, "urban_tier": "large_city"},
            {"name": "Bærum", "region": "Akershus", "weight": 0.052, "urban_tier": "metro"},
            {"name": "Kristiansand", "region": "Agder", "weight": 0.050, "urban_tier": "large_city"},
            {"name": "Drammen", "region": "Buskerud", "weight": 0.045, "urban_tier": "large_city"},
            {"name": "Fredrikstad", "region": "Østfold", "weight": 0.038, "urban_tier": "medium_city"},
            {"name": "Tromsø", "region": "Troms", "weight": 0.036, "urban_tier": "medium_city"},
            {"name": "Sandnes", "region": "Rogaland", "weight": 0.036, "urban_tier": "medium_city"},
            {"name": "Ålesund", "region": "Møre og Romsdal", "weight": 0.030, "urban_tier": "medium_city"},
            {"name": "Bodø", "region": "Nordland", "weight": 0.026, "urban_tier": "medium_city"},
            {"name": "Tønsberg", "region": "Vestfold", "weight": 0.027, "urban_tier": "town"},
            {"name": "Hamar", "region": "Innlandet", "weight": 0.022, "urban_tier": "town"},
            {"name": "Lillehammer", "region": "Innlandet", "weight": 0.020, "urban_tier": "town"},
            {"name": "Molde", "region": "Møre og Romsdal", "weight": 0.020, "urban_tier": "town"},
            {"name": "Alta", "region": "Finnmark", "weight": 0.015, "urban_tier": "rural"},
            {"name": "Voss", "region": "Vestland", "weight": 0.014, "urban_tier": "rural"},
            {"name": "Røros", "region": "Trøndelag", "weight": 0.010, "urban_tier": "rural"},
            {"name": "Svolvær (Vågan)", "region": "Nordland", "weight": 0.012, "urban_tier": "rural"},
            {"name": "Skien", "region": "Telemark", "weight": 0.036, "urban_tier": "medium_city"},
        ],
        "education_levels": [
            {"name": "Grunnskole", "rank": 0},
            {"name": "Videregående skole", "rank": 1},
            {"name": "Fagskole / kort høyere utdanning", "rank": 2},
            {"name": "Universitet og høgskole (bachelor/master)", "rank": 3},
            {"name": "Forskerutdanning (PhD)", "rank": 4},
        ],
        "education_by_age_band": {
            "18-24": [0.12, 0.56, 0.20, 0.12, 0.00],
            "25-34": [0.08, 0.32, 0.16, 0.42, 0.02],
            "35-44": [0.09, 0.33, 0.16, 0.39, 0.03],
            "45-54": [0.10, 0.39, 0.16, 0.32, 0.03],
            "55-64": [0.13, 0.44, 0.16, 0.25, 0.02],
            "65-74": [0.21, 0.44, 0.14, 0.19, 0.02],
            "75-89": [0.35, 0.39, 0.11, 0.14, 0.01],
        },
        "marital_by_age_band": {
            "18-24": {"ugift": 0.85, "samboer": 0.13, "gift": 0.02, "skilt": 0.00, "enke/enkemann": 0.00},
            "25-34": {"ugift": 0.37, "samboer": 0.36, "gift": 0.24, "skilt": 0.03, "enke/enkemann": 0.00},
            "35-44": {"ugift": 0.20, "samboer": 0.26, "gift": 0.44, "skilt": 0.10, "enke/enkemann": 0.00},
            "45-54": {"ugift": 0.15, "samboer": 0.18, "gift": 0.50, "skilt": 0.16, "enke/enkemann": 0.01},
            "55-64": {"ugift": 0.13, "samboer": 0.14, "gift": 0.52, "skilt": 0.18, "enke/enkemann": 0.03},
            "65-74": {"ugift": 0.09, "samboer": 0.10, "gift": 0.53, "skilt": 0.18, "enke/enkemann": 0.10},
            "75-89": {"ugift": 0.07, "samboer": 0.05, "gift": 0.41, "skilt": 0.13, "enke/enkemann": 0.34},
        },
        "names": {
            "female": {
                "pre_1960": [
                    "Bjørg", "Anne", "Inger", "Marit", "Berit", "Kari",
                    "Liv", "Astrid", "Solveig", "Randi", "Grete", "Gerd",
                ],
                "1960_1989": [
                    "Silje", "Camilla", "Kristine", "Hanne", "Marte", "Ida",
                    "Ingrid", "Linn", "Stine", "Marianne", "Trine", "Hilde",
                    "Nina", "Heidi", "Siri", "Amina", "Sara",
                ],
                "1990_plus": [
                    "Nora", "Emma", "Sofie", "Maja", "Olivia", "Ella",
                    "Emilie", "Thea", "Amalie", "Vilde", "Frida", "Linnea",
                    "Sunniva", "Aurora", "Tuva", "Aisha", "Leah",
                ],
            },
            "male": {
                "pre_1960": [
                    "Jan", "Per", "Bjørn", "Ole", "Kjell", "Lars",
                    "Arne", "Knut", "Svein", "Tor", "Hans", "Odd",
                ],
                "1960_1989": [
                    "Thomas", "Anders", "Martin", "Kristian", "Stian", "Espen",
                    "Morten", "Andreas", "Henrik", "Øyvind", "Marius", "Eirik",
                    "Håkon", "Jørgen", "Kjetil", "Mohammed", "David",
                ],
                "1990_plus": [
                    "Lukas", "Jakob", "Emil", "Filip", "Oliver", "Noah",
                    "Oskar", "William", "Sander", "Magnus", "Jonas", "Mathias",
                    "Tobias", "Kasper", "Henrik", "Isak", "Omar",
                ],
            },
            "surnames": [
                "Hansen", "Johansen", "Olsen", "Larsen", "Andersen", "Pedersen",
                "Nilsen", "Kristiansen", "Jensen", "Karlsen", "Johnsen", "Pettersen",
                "Eriksen", "Berg", "Haugen", "Hagen", "Johannessen", "Andreassen",
                "Jacobsen", "Dahl", "Jørgensen", "Henriksen", "Lund", "Halvorsen",
                "Sørensen", "Jakobsen", "Moen", "Gundersen", "Iversen", "Strand",
                "Solberg", "Svendsen", "Eide", "Knutsen", "Martinsen", "Paulsen",
                "Bakken", "Kristoffersen", "Mathisen", "Lie", "Amundsen", "Nygård",
            ],
        },
        "occupations": [
            {"title": "Helsefagarbeider", "code": "5321", "weight": 0.085, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "helse"},
            {"title": "Sykepleier", "code": "2221", "weight": 0.070, "min_age": 22, "max_age": 67, "min_edu": 3, "sector": "helse"},
            {"title": "Grunnskolelærer", "code": "2341", "weight": 0.065, "min_age": 23, "max_age": 67, "min_edu": 3, "sector": "utdanning"},
            {"title": "Programvareutvikler", "code": "2512", "weight": 0.065, "min_age": 21, "max_age": 67, "min_edu": 2, "sector": "tech"},
            {"title": "Butikkmedarbeider", "code": "5223", "weight": 0.065, "min_age": 18, "max_age": 67, "min_edu": 0, "sector": "handel"},
            {"title": "Tømrer", "code": "7115", "weight": 0.050, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "bygg"},
            {"title": "Elektriker", "code": "7411", "weight": 0.045, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "bygg"},
            {"title": "Regnskapsfører", "code": "3313", "weight": 0.045, "min_age": 22, "max_age": 67, "min_edu": 2, "sector": "økonomi"},
            {"title": "Saksbehandler i offentlig sektor", "code": "3359", "weight": 0.055, "min_age": 23, "max_age": 67, "min_edu": 2, "sector": "offentlig"},
            {"title": "Barnehagelærer", "code": "2342", "weight": 0.050, "min_age": 22, "max_age": 67, "min_edu": 3, "sector": "utdanning"},
            {"title": "Yrkessjåfør", "code": "8332", "weight": 0.042, "min_age": 21, "max_age": 67, "min_edu": 1, "sector": "transport"},
            {"title": "Sivilingeniør innen energi", "code": "2149", "weight": 0.045, "min_age": 24, "max_age": 67, "min_edu": 3, "sector": "energi"},
            {"title": "Kokk", "code": "5120", "weight": 0.035, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "servering"},
            {"title": "Lagerarbeider", "code": "4321", "weight": 0.045, "min_age": 18, "max_age": 67, "min_edu": 0, "sector": "logistikk"},
            {"title": "Lege", "code": "2211", "weight": 0.025, "min_age": 27, "max_age": 69, "min_edu": 3, "sector": "helse"},
            {"title": "Forsker", "code": "2310", "weight": 0.020, "min_age": 28, "max_age": 69, "min_edu": 4, "sector": "akademia"},
            {"title": "Fisker / havbruksoperatør", "code": "6221", "weight": 0.030, "min_age": 19, "max_age": 67, "min_edu": 1, "sector": "maritim"},
            {"title": "Kundebehandler", "code": "4222", "weight": 0.045, "min_age": 18, "max_age": 67, "min_edu": 1, "sector": "service"},
        ],
        "constraints": {
            "min_working_age": 18,
            "typical_retirement_age": 67,
            "translationese_markers": [
                "navigere utfordringer",
                "lidenskapelig opptatt av å gjøre en forskjell",
                "i hjertet av",
                "komfortabel bosituasjon",
            ],
        },
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _weighted_choice(rng: random.Random, items: list[Any], weights: list[float]) -> Any:
    total = sum(weights)
    if total <= 0:
        return rng.choice(items)
    r = rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if r <= acc:
            return item
    return items[-1]


def _deterministic_uuid(rng: random.Random) -> str:
    b = bytearray(rng.getrandbits(8) for _ in range(16))
    b[6] = (b[6] & 0x0F) | 0x40
    b[8] = (b[8] & 0x3F) | 0x80
    h = b.hex()
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def _load_locale(locale_name: str | None, config_path: str | None) -> dict[str, Any]:
    if config_path:
        p = pathlib.Path(config_path)
        if not p.is_file():
            raise SystemExit(f"Config file not found: {p}")
        return json.loads(p.read_text(encoding="utf-8"))
    if locale_name and locale_name in BUILTIN_LOCALES:
        return BUILTIN_LOCALES[locale_name]
    available = ", ".join(sorted(BUILTIN_LOCALES.keys()))
    raise SystemExit(f"Unknown locale '{locale_name}'. Built-in presets: {available} (or pass --config).")


def _cohort_for_birth_year(birth_year: int) -> str:
    if birth_year < 1960:
        return "pre_1960"
    if birth_year < 1990:
        return "1960_1989"
    return "1990_plus"


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


# ---------------------------------------------------------------------------
# Subcommand: init
# ---------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> int:
    target = pathlib.Path(args.directory).resolve()
    locale_key = args.locale
    if locale_key == "custom":
        cfg = json.loads(json.dumps(BUILTIN_LOCALES["sv-SE"]))
        cfg["locale"] = "xx-XX"
        cfg["country"] = "Custom Country"
        cfg["language"] = "Target Language"
        cfg["source"] = "Replace with official national statistics tables"
    else:
        cfg = _load_locale(locale_key, None)

    (target / "configs").mkdir(parents=True, exist_ok=True)
    (target / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (target / "data" / "tables").mkdir(parents=True, exist_ok=True)
    (target / "eval").mkdir(parents=True, exist_ok=True)

    cfg_file = target / "configs" / "locale.json"
    cfg_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    (target / "data" / "raw" / "README.md").write_text(
        f"# Raw National Statistics ({cfg['locale']})\n\n"
        f"Place raw PxWeb / census downloads here with source URL, retrieval date, and license.\n"
        f"Default reference: {cfg['source']}\n",
        encoding="utf-8",
    )
    (target / "data" / "tables" / "README.md").write_text(
        "# Normalized Probability Tables\n\n"
        "Store cleaned conditional distribution tables exported into `configs/locale.json` here.\n",
        encoding="utf-8",
    )

    pipeline_path = target / "pipeline.py"
    pipeline_path.write_text(
        _render_pipeline_code(
            locale_cfg=cfg,
            seeds_path="data/seeds.jsonl",
            model_alias="local-vllm",
            extensions=[],
        ),
        encoding="utf-8",
    )

    summary = {
        "status": "ok",
        "directory": str(target),
        "locale": cfg["locale"],
        "files_created": [
            str(cfg_file),
            str(pipeline_path),
            str(target / "data" / "raw" / "README.md"),
            str(target / "data" / "tables" / "README.md"),
        ],
        "next_steps": [
            f"python3 scripts/personas_cli.py sample --config {cfg_file} --count 100 --out {target / 'data/seeds.jsonl'}",
            f"python3 scripts/personas_cli.py audit {target / 'data/seeds.jsonl'} --config {cfg_file}",
        ],
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Initialized Nemotron-Personas workspace at {target} (locale: {cfg['locale']})")
        for f in summary["files_created"]:
            print(f"  - {f}")
        print("\nNext steps:")
        for step in summary["next_steps"]:
            print(f"  {step}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: sample
# ---------------------------------------------------------------------------


def _sample_employment_and_occupation(
    rng: random.Random,
    age: int,
    edu_rank: int,
    cfg: dict[str, Any],
) -> tuple[str, str, str]:
    retire_age = int(cfg.get("constraints", {}).get("typical_retirement_age", 66))
    if age >= retire_age + 2:
        if rng.random() < 0.94:
            return "retired", "not_in_workforce", ""
    elif age >= retire_age - 2:
        if rng.random() < 0.45:
            return "retired", "not_in_workforce", ""
    elif age <= 24:
        r = rng.random()
        if r < 0.36:
            return "student", "student", ""
        if r < 0.45:
            return "unemployed", "not_in_workforce", ""
    else:
        r = rng.random()
        if r < 0.06:
            return "unemployed", "not_in_workforce", ""
        if r < 0.09:
            return "not_in_workforce", "not_in_workforce", ""

    eligible = [
        o for o in cfg["occupations"]
        if o["min_age"] <= age <= o["max_age"] and o["min_edu"] <= edu_rank
    ]
    if not eligible:
        # Relax max_age for working seniors while strictly preserving min_age & min_edu
        eligible = [
            o for o in cfg["occupations"]
            if o["min_age"] <= age and o["min_edu"] <= edu_rank
        ]
    if not eligible:
        return "not_in_workforce", "not_in_workforce", ""

    chosen = _weighted_choice(rng, eligible, [float(o["weight"]) for o in eligible])
    return "employed", chosen["title"], chosen.get("code", "")


def cmd_sample(args: argparse.Namespace) -> int:
    cfg = _load_locale(args.locale, args.config)
    rng = random.Random(args.seed)

    # Filter municipalities if requested
    municipalities = list(cfg["municipalities"])
    if args.municipality:
        wanted = _norm(args.municipality)
        municipalities = [m for m in municipalities if _norm(m["name"]) == wanted or wanted in _norm(m["name"])]
        if not municipalities:
            # Allow targeting any custom municipality name gracefully while warning
            municipalities = [{
                "name": args.municipality,
                "region": args.region or "Unknown region",
                "weight": 1.0,
                "urban_tier": "custom",
            }]
    elif args.region:
        wanted_r = _norm(args.region)
        municipalities = [m for m in municipalities if wanted_r in _norm(m["region"])]
        if not municipalities:
            raise SystemExit(f"No municipalities found matching region '{args.region}'.")

    # Filter age bands by min/max age
    min_age = args.min_age
    max_age = args.max_age
    age_bands = []
    for band in cfg["age_bands"]:
        lo = max(band["min"], min_age) if min_age is not None else band["min"]
        hi = min(band["max"], max_age) if max_age is not None else band["max"]
        if lo <= hi:
            frac = (hi - lo + 1) / (band["max"] - band["min"] + 1)
            age_bands.append({"label": band["label"], "min": lo, "max": hi, "weight": band["weight"] * frac})
    if not age_bands:
        raise SystemExit(f"No valid ages in range [{min_age}, {max_age}].")

    sex_keys = list(cfg["sex_weights"].keys())
    sex_w = [float(cfg["sex_weights"][k]) for k in sex_keys]
    edu_levels = cfg["education_levels"]
    ref_year = int(cfg.get("reference_year", REFERENCE_YEAR))

    records: list[dict[str, Any]] = []
    for _ in range(args.count):
        band = _weighted_choice(rng, age_bands, [b["weight"] for b in age_bands])
        age = rng.randint(band["min"], band["max"])
        birth_year = ref_year - age
        sex = _weighted_choice(rng, sex_keys, sex_w)

        cohort = _cohort_for_birth_year(birth_year)
        first_pool = cfg["names"][sex].get(cohort) or cfg["names"][sex]["1960_1989"]
        first_name = rng.choice(first_pool)
        last_name = rng.choice(cfg["names"]["surnames"])

        muni = _weighted_choice(rng, municipalities, [float(m["weight"]) for m in municipalities])

        edu_weights = cfg["education_by_age_band"].get(band["label"], [0.1, 0.4, 0.2, 0.3, 0.0])
        edu = _weighted_choice(rng, edu_levels, edu_weights)
        # Guard: no PhD under 26, no 3yr+ university degree under 21
        if edu["rank"] >= 4 and age < 26:
            edu = edu_levels[min(3, len(edu_levels) - 1)]
        if edu["rank"] >= 3 and age < 21:
            edu = edu_levels[min(1, len(edu_levels) - 1)]

        emp_status, occupation, occ_code = _sample_employment_and_occupation(rng, age, edu["rank"], cfg)

        marital_dist = cfg["marital_by_age_band"].get(band["label"], {"single": 1.0})
        marital_status = _weighted_choice(rng, list(marital_dist.keys()), [float(v) for v in marital_dist.values()])

        ocean = {trait: rng.choice(OCEAN_LEVELS) for trait in OCEAN_TRAITS}

        row = {
            "uuid": _deterministic_uuid(rng),
            "locale": cfg["locale"],
            "sex": sex,
            "age": age,
            "birth_year": birth_year,
            "first_name": first_name,
            "last_name": last_name,
            "name": f"{first_name} {last_name}",
            "municipality": muni["name"],
            "region": muni["region"],
            "urban_tier": muni.get("urban_tier", "unknown"),
            "education_level": edu["name"],
            "education_rank": edu["rank"],
            "employment_status": emp_status,
            "occupation": occupation,
            "occupation_code": occ_code,
            "marital_status": marital_status,
            **ocean,
        }
        records.append(row)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "status": "ok",
        "locale": cfg["locale"],
        "count": len(records),
        "seed": args.seed,
        "municipality_filter": args.municipality,
        "region_filter": args.region,
        "out": str(out_path),
        "sample_record": records[0] if records else None,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Sampled {len(records)} grounded persona seeds ({cfg['locale']}) -> {out_path}")
        if records:
            r0 = records[0]
            print(
                f"  Example: {r0['name']} ({r0['age']}y, {r0['sex']}, {r0['municipality']} / {r0['region']}, "
                f"{r0['occupation']}, {r0['education_level']})"
            )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: emit-pipeline
# ---------------------------------------------------------------------------


def _render_pipeline_code(
    locale_cfg: dict[str, Any],
    seeds_path: str,
    model_alias: str,
    extensions: list[str],
    pgm_class: str | None = None,
    evidence: dict[str, Any] | None = None,
) -> str:
    lang = locale_cfg.get("language", "Target Language")
    locale = locale_cfg.get("locale", "sv-SE")
    pfx = "person." if pgm_class else ""
    ext_block = ""
    if extensions:
        ext_lines = []
        for ext in extensions:
            safe_col = re.sub(r"[^a-zA-Z0-9_]", "_", ext.strip().lower())
            ext_lines.append(
                f'''    # Optional experimental extension (kept separate from official Nemotron-Personas core)
    builder.add_column(
        dd.LLMTextColumnConfig(
            name="ext_{safe_col}",
            model_alias=MODEL_ALIAS,
            prompt=(
                f"Write a concise 2-3 sentence note in {lang} describing {{{{ {pfx}name }}}}'s "
                f"perspective and everyday habits regarding '{ext.strip()}', grounded in their age ({{{{ {pfx}age }}}}), "
                f"municipality ({{{{ {pfx}municipality }}}}), occupation ({{{{ {pfx}occupation }}}}), and persona: {{{{ persona }}}}"
            ),
        )
    )'''
            )
        ext_block = "\n\n" + "\n\n".join(ext_lines)

    if pgm_class:
        plugin_import = "from data_designer_plugins.pgm_generator_plugin import PGMGeneratorPluginConfig\n"
        install_note = "Install: pip install data-designer pydantic && git clone https://github.com/NVIDIA-NeMo/SDG-PGMs.git"
        evidence_repr = repr(evidence or {})
        stage12_header = f'  Stage 1: OCEAN Big-Five traits (SamplerColumnConfig)\n  Stage 2: Cascaded Bayesian network via NVIDIA-NeMo/SDG-PGMs ({pgm_class})'
        stage12_block = f'''    # Stage 1: OCEAN Big-Five traits (independent behavioral anchor)
    for trait in ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"):
        builder.add_column(
            dd.SamplerColumnConfig(
                name=trait,
                sampler_type="category",
                params=dd.CategorySamplerParams(values=["low", "medium", "high"]),
            )
        )

    # Stage 2: Demographically grounded sampling via NVIDIA-NeMo/SDG-PGMs plugin
    builder.add_column(
        PGMGeneratorPluginConfig(
            name="person",
            generator_class="{pgm_class}",
            evidence={evidence_repr},
        )
    )'''
    else:
        plugin_import = ""
        install_note = "Install: pip install data-designer pydantic"
        stage12_header = f"  Stage 1: OCEAN Big-Five traits (from grounded seeds)\n  Stage 2: Demographically grounded census/stats seeds ({seeds_path})"
        stage12_block = '''    # Stages 1 & 2: Attach statistically grounded demographic + OCEAN seeds
    builder.with_seed_dataset(
        dd.LocalFileSeedDatasetReference(path=seeds_path)
    )'''

    return f'''#!/usr/bin/env python3
"""NeMo Data Designer 4-Stage Persona Pipeline ({locale}).

Generated by nemotron-personas-builder.
Architecture aligned with NVIDIA NeMo Data Designer & NVIDIA-NeMo/SDG-PGMs:
{stage12_header}
  Stage 3: Structured persona attributes (LLMStructuredColumnConfig + Pydantic)
  Stage 4: Native-language narrative personas (LLMTextColumnConfig)

{install_note}
Run preview: python3 pipeline.py --preview 5
Run full:    python3 pipeline.py --num-records 1000
"""

from __future__ import annotations

import argparse
from typing import List
from pydantic import BaseModel, Field
import data_designer.config as dd
from data_designer.interface import DataDesigner
{plugin_import}
LOCALE = "{locale}"
LANGUAGE = "{lang}"
SEEDS_PATH = "{seeds_path}"
MODEL_ALIAS = "{model_alias}"


class PersonaAttributes(BaseModel):
    skills_and_expertise_list: List[str] = Field(
        description="4-6 realistic practical skills in {lang} matching age, education, and occupation"
    )
    hobbies_and_interests_list: List[str] = Field(
        description="3-5 everyday hobbies in {lang} realistic for the person's municipality, age, and OCEAN profile"
    )
    cultural_background: str = Field(
        description="1-2 sentences in {lang} on local/regional roots without stereotypes or translationese"
    )
    career_goals_and_ambitions: str = Field(
        description="1-2 sentences in {lang} matching employment_status (retired/student/employed)"
    )


def build_config(seeds_path: str = SEEDS_PATH) -> dd.DataDesignerConfigBuilder:
    builder = dd.DataDesignerConfigBuilder()

{stage12_block}

    # Stage 3: Structured attributes (strict Pydantic schema)
    builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="attributes",
            model_alias=MODEL_ALIAS,
            system_prompt=(
                "You are a native {lang} demographic data writer. "
                "Write natural, idiomatic {lang}. Avoid stiff encyclopedic phrases, anglicisms, "
                "or idealized clichés. Respect exact demographic facts (age, municipality, occupation, education)."
            ),
            prompt=(
                "Generate structured persona attributes in {lang} for:\\n"
                "- Name: {{{{ {pfx}name }}}} ({{{{ {pfx}sex }}}}, age {{{{ {pfx}age }}}}, born {{{{ {pfx}birth_year }}}})\\n"
                "- Location: {{{{ {pfx}municipality }}}}, {{{{ {pfx}region }}}} ({{{{ {pfx}urban_tier }}}})\\n"
                "- Education: {{{{ {pfx}education_level }}}}\\n"
                "- Employment: {{{{ {pfx}employment_status }}}} — {{{{ {pfx}occupation }}}}\\n"
                "- Marital status: {{{{ {pfx}marital_status }}}}\\n"
                "- OCEAN traits: O={{{{ openness }}}}, C={{{{ conscientiousness }}}}, "
                "E={{{{ extraversion }}}}, A={{{{ agreeableness }}}}, N={{{{ neuroticism }}}}"
            ),
            output_format=PersonaAttributes,
        )
    )

    # Stage 4a: Core native-language persona narrative
    builder.add_column(
        dd.LLMTextColumnConfig(
            name="persona",
            model_alias=MODEL_ALIAS,
            system_prompt=(
                "Write 1 short paragraph (3-4 sentences) in completely natural, everyday {lang}. "
                "No bullet points. Do not translate English idioms. Let the OCEAN traits subtly shape tone and habits."
            ),
            prompt=(
                "Write a realistic persona bio in {lang} for {{{{ {pfx}name }}}}, {{{{ {pfx}age }}}} years old, "
                "living in {{{{ {pfx}municipality }}}} ({{{{ {pfx}region }}}}). "
                "Employment: {{{{ {pfx}employment_status }}}} ({{{{ {pfx}occupation }}}}). "
                "Education: {{{{ {pfx}education_level }}}}. Marital status: {{{{ {pfx}marital_status }}}}. "
                "Hobbies: {{{{ attributes.hobbies_and_interests_list }}}}. "
                "Background: {{{{ attributes.cultural_background }}}}."
            ),
        )
    )

    # Stage 4b: Professional / daily-life persona narrative
    builder.add_column(
        dd.LLMTextColumnConfig(
            name="professional_persona",
            model_alias=MODEL_ALIAS,
            system_prompt=(
                "Write 2-3 sentences in natural {lang} describing their work life, studies, or retirement routines. "
                "Stay 100% consistent with employment_status and age."
            ),
            prompt=(
                "Describe {{{{ {pfx}name }}}}'s work or daily routine in {lang}. "
                "Status: {{{{ {pfx}employment_status }}}}, occupation: {{{{ {pfx}occupation }}}}, "
                "skills: {{{{ attributes.skills_and_expertise_list }}}}, "
                "goals: {{{{ attributes.career_goals_and_ambitions }}}}."
            ),
        )
    ){ext_block}

    return builder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeMo Data Designer persona pipeline ({locale})")
    parser.add_argument("--seeds", default=SEEDS_PATH, help="Path to demographic seeds JSONL")
    parser.add_argument("--preview", type=int, default=0, help="Preview N records instead of full run")
    parser.add_argument("--num-records", type=int, default=100, help="Number of records for full create()")
    args = parser.parse_args()

    designer = DataDesigner()
    builder = build_config(seeds_path=args.seeds)

    if args.preview > 0:
        results = designer.preview(builder, num_records=args.preview)
        results.display_sample_record()
    else:
        job = designer.create(builder, num_records=args.num_records)
        print("Created dataset:", job)


if __name__ == "__main__":
    main()
'''


def cmd_emit_pipeline(args: argparse.Namespace) -> int:
    cfg = _load_locale(args.locale, args.config)
    exts = [e.strip() for e in (args.extensions or "").split(",") if e.strip()]
    evidence = json.loads(args.evidence) if args.evidence else None
    code = _render_pipeline_code(
        cfg,
        args.seeds,
        args.model_alias,
        exts,
        pgm_class=args.pgm_class,
        evidence=evidence,
    )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(code, encoding="utf-8")

    result = {
        "status": "ok",
        "locale": cfg["locale"],
        "out": str(out),
        "model_alias": args.model_alias,
        "stage2_mode": "sdg-pgms" if args.pgm_class else "seed-jsonl",
        "pgm_class": args.pgm_class,
        "core_only": len(exts) == 0,
        "extensions": exts,
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        mode = "lean official core" if not exts else f"core + extensions ({', '.join(exts)})"
        s2 = f"SDG-PGMs: {args.pgm_class}" if args.pgm_class else f"seeds: {args.seeds}"
        print(f"Wrote NeMo Data Designer pipeline ({mode}, {s2}) -> {out}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: audit
# ---------------------------------------------------------------------------

PII_PATTERNS = {
    "national_id_like": re.compile(r"\b(?:19|20)?\d{6}[-+]\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+46|\+47|07\d)[-\s]?\d{2,3}[-\s]?\d{2,3}[-\s]?\d{2}\b"),
}


def _tvd(obs_counts: dict[str, int], ref_probs: dict[str, float]) -> float:
    total = sum(obs_counts.values())
    if total == 0:
        return 0.0
    keys = set(obs_counts.keys()) | set(ref_probs.keys())
    return 0.5 * sum(abs((obs_counts.get(k, 0) / total) - ref_probs.get(k, 0.0)) for k in keys)


def cmd_audit(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.input)
    if not path.is_file():
        raise SystemExit(f"Input file not found: {path}")
    rows = _read_jsonl(path)
    if not rows:
        raise SystemExit(f"No rows found in {path}")

    cfg = _load_locale(args.locale, args.config) if (args.locale or args.config) else None
    occ_lookup = {o["title"]: o for o in cfg["occupations"]} if cfg else {}
    markers = [m.lower() for m in cfg.get("constraints", {}).get("translationese_markers", [])] if cfg else []

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    sex_counts: collections.Counter[str] = collections.Counter()
    age_band_counts: collections.Counter[str] = collections.Counter()
    first_names: collections.Counter[str] = collections.Counter()
    full_names: collections.Counter[str] = collections.Counter()
    municipalities: collections.Counter[str] = collections.Counter()

    cohort_mismatches = 0
    translationese_hits = 0
    pii_hits = 0
    empty_narratives = 0
    has_narrative = False

    for idx, r in enumerate(rows):
        age = r.get("age")
        sex = r.get("sex")
        emp = r.get("employment_status")
        occ = (r.get("occupation") or "").strip()
        edu_rank = r.get("education_rank")
        fname = (r.get("first_name") or "").strip()
        full = (r.get("name") or "").strip()
        muni = (r.get("municipality") or r.get("kommun") or "").strip()

        if sex:
            sex_counts[sex] += 1
        if fname:
            first_names[fname] += 1
        if full:
            full_names[full] += 1
        if muni:
            municipalities[muni] += 1

        if isinstance(age, int):
            if cfg:
                for b in cfg["age_bands"]:
                    if b["min"] <= age <= b["max"]:
                        age_band_counts[b["label"]] += 1
                        break

            # Impossible combinations
            if age < 15 and emp == "employed":
                errors.append({"row": idx, "rule": "underage_employed", "detail": f"age={age}, occupation={occ}"})
            if age < 55 and emp == "retired":
                errors.append({"row": idx, "rule": "underage_retired", "detail": f"age={age}"})
            if isinstance(edu_rank, int):
                if edu_rank >= 4 and age < 25:
                    errors.append({"row": idx, "rule": "underage_phd", "detail": f"age={age}, edu_rank={edu_rank}"})
                if edu_rank >= 3 and age < 20:
                    errors.append({"row": idx, "rule": "underage_university_degree", "detail": f"age={age}, edu_rank={edu_rank}"})

            if emp in ("retired", "not_in_workforce", "unemployed") and occ not in ("", "not_in_workforce", "retired", "student"):
                errors.append({"row": idx, "rule": "workforce_occupation_conflict", "detail": f"employment_status={emp}, occupation={occ}"})

            if occ in occ_lookup:
                spec = occ_lookup[occ]
                if age < spec["min_age"]:
                    errors.append({"row": idx, "rule": "occupation_min_age", "detail": f"age={age} < {spec['min_age']} for {occ}"})
                if isinstance(edu_rank, int) and edu_rank < spec["min_edu"]:
                    errors.append({"row": idx, "rule": "occupation_min_edu", "detail": f"edu_rank={edu_rank} < {spec['min_edu']} for {occ}"})

            # Cohort name realism check
            if cfg and fname and sex in cfg["names"]:
                birth_year = r.get("birth_year", cfg.get("reference_year", REFERENCE_YEAR) - age)
                expected_cohort = _cohort_for_birth_year(birth_year)
                if expected_cohort == "pre_1960" and fname in cfg["names"][sex].get("1990_plus", []) and fname not in cfg["names"][sex].get("pre_1960", []):
                    cohort_mismatches += 1
                elif expected_cohort == "1990_plus" and fname in cfg["names"][sex].get("pre_1960", []) and fname not in cfg["names"][sex].get("1990_plus", []):
                    cohort_mismatches += 1

        # Narrative checks if present
        for col in ("persona", "professional_persona"):
            if col in r:
                has_narrative = True
                text = (r.get(col) or "").strip()
                if len(text) < 25:
                    empty_narratives += 1
                low = text.lower()
                if any(m in low for m in markers):
                    translationese_hits += 1
                for pii_name, pat in PII_PATTERNS.items():
                    if pat.search(text):
                        pii_hits += 1
                        errors.append({"row": idx, "rule": f"pii_{pii_name}", "detail": f"Matched in {col}"})

    # Name diversity metrics
    n = len(rows)
    unique_full_ratio = len(full_names) / n if full_names else 1.0
    top5_first_share = sum(c for _, c in first_names.most_common(5)) / n if first_names else 0.0
    if n >= 50 and top5_first_share > 0.35:
        warnings.append({"rule": "name_collapse", "detail": f"Top 5 first names account for {top5_first_share:.1%} of rows"})
    if cohort_mismatches > 0:
        warnings.append({"rule": "name_cohort_mismatch", "detail": f"{cohort_mismatches} rows have first names atypical for their birth cohort"})
    if translationese_hits > 0:
        warnings.append({"rule": "translationese_detected", "detail": f"{translationese_hits} narrative fields matched translationese markers"})
    if empty_narratives > 0:
        warnings.append({"rule": "short_or_empty_narrative", "detail": f"{empty_narratives} narrative fields are < 25 chars"})

    # Distribution drift (TVD)
    drift: dict[str, float] = {}
    if cfg and n >= 100:
        sex_tvd = _tvd(dict(sex_counts), cfg["sex_weights"])
        drift["sex_tvd"] = round(sex_tvd, 4)
        if sex_tvd > 0.08:
            warnings.append({"rule": "sex_drift", "detail": f"Sex TVD={sex_tvd:.3f} (> 0.08)"})

        ref_age = {b["label"]: float(b["weight"]) for b in cfg["age_bands"]}
        age_tvd = _tvd(dict(age_band_counts), ref_age)
        drift["age_band_tvd"] = round(age_tvd, 4)
        if age_tvd > 0.10:
            warnings.append({"rule": "age_drift", "detail": f"Age-band TVD={age_tvd:.3f} (> 0.10; expected if age-filtered)"})

    status = "fail" if errors else ("warn" if warnings else "pass")
    report = {
        "status": status,
        "file": str(path),
        "rows_audited": n,
        "unique_municipalities": len(municipalities),
        "unique_full_name_ratio": round(unique_full_ratio, 4),
        "top5_first_name_share": round(top5_first_share, 4),
        "has_narrative_columns": has_narrative,
        "pii_hits": pii_hits,
        "translationese_hits": translationese_hits,
        "drift": drift,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:20],
        "warnings": warnings[:20],
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Audit status: {status.upper()} ({n} rows in {path.name})")
        print(f"  Municipalities: {len(municipalities)} | Unique full names: {unique_full_ratio:.1%} | Top-5 first-name share: {top5_first_share:.1%}")
        if drift:
            print(f"  Distribution TVD: {drift}")
        if errors:
            print(f"  ERRORS ({len(errors)}):")
            for e in errors[:10]:
                print(f"    - row {e['row']} [{e['rule']}]: {e['detail']}")
        if warnings:
            print(f"  WARNINGS ({len(warnings)}):")
            for w in warnings[:10]:
                print(f"    - [{w['rule']}]: {w['detail']}")

    return 2 if status == "fail" else 0


# ---------------------------------------------------------------------------
# Subcommand: vibe-pack
# ---------------------------------------------------------------------------


def cmd_vibe_pack(args: argparse.Namespace) -> int:
    if len(args.models) < 2:
        raise SystemExit("Provide at least 2 models as name=path.jsonl (e.g. --models gemma4=a.jsonl nemotron=b.jsonl).")

    model_rows: dict[str, dict[str, dict[str, Any]]] = {}
    model_names: list[str] = []
    for spec in args.models:
        if "=" not in spec:
            raise SystemExit(f"Invalid --models entry '{spec}'. Expected name=path.jsonl")
        mname, mpath = spec.split("=", 1)
        rows = _read_jsonl(pathlib.Path(mpath))
        by_key = {str(r.get("uuid", i)): r for i, r in enumerate(rows)}
        model_rows[mname] = by_key
        model_names.append(mname)

    common_keys = sorted(set.intersection(*(set(d.keys()) for d in model_rows.values())))
    if not common_keys:
        raise SystemExit("No matching seed UUIDs / indices found across the provided model files.")

    rng = random.Random(args.seed)
    rng.shuffle(common_keys)
    selected = common_keys[: args.sample]

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = []
    answer_key = {}
    for item_idx, key in enumerate(selected, start=1):
        shuffled_models = list(model_names)
        rng.shuffle(shuffled_models)
        base = model_rows[shuffled_models[0]][key]
        seed_meta = {
            "name": base.get("name", ""),
            "age": base.get("age", ""),
            "sex": base.get("sex", ""),
            "municipality": base.get("municipality") or base.get("kommun", ""),
            "region": base.get("region") or base.get("lan", ""),
            "occupation": base.get("occupation", ""),
            "education_level": base.get("education_level", ""),
        }
        candidates = []
        item_key_map = {}
        for slot_i, mname in enumerate(shuffled_models):
            label = f"Candidate {chr(65 + slot_i)}"
            rec = model_rows[mname][key]
            item_key_map[label] = mname
            candidates.append({
                "label": label,
                "persona": rec.get("persona", "(no persona field)"),
                "professional_persona": rec.get("professional_persona", ""),
            })
        answer_key[f"item_{item_idx:03d}"] = {"uuid": key, "mapping": item_key_map}
        items.append({"item_id": f"item_{item_idx:03d}", "seed": seed_meta, "candidates": candidates})

    # Write answer_key.json
    (out_dir / "answer_key.json").write_text(
        json.dumps(answer_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Write blind Markdown review sheet
    md_lines = [
        "# Blind Native-Speaker Persona Vibe-Check",
        "",
        "Score each candidate 1–5 on **Naturalness** (idiomatic language, no translationese), "
        "**Cultural/Regional Realism**, and **Distinctiveness**, then pick a **Winner**.",
        "",
    ]
    for it in items:
        s = it["seed"]
        md_lines.append(f"## {it['item_id']} — {s['name']} ({s['age']}, {s['municipality']}, {s['occupation']})")
        md_lines.append("")
        for c in it["candidates"]:
            md_lines.append(f"### {c['label']}")
            md_lines.append(c["persona"])
            if c["professional_persona"]:
                md_lines.append("")
                md_lines.append(f"*Work/routine:* {c['professional_persona']}")
            md_lines.append("")
        md_lines.append("- **Winner:** ___  | **Notes:** ___")
        md_lines.append("")
    (out_dir / "vibe_review.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Write self-contained interactive HTML reviewer
    items_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Blind Native-Speaker Persona Vibe-Check</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; background: #0f172a; color: #e2e8f0; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 1.25rem; margin-bottom: 1.25rem; }}
  .meta {{ color: #94a3b8; font-size: 0.9rem; margin-bottom: 1rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; }}
  .cand {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 1rem; }}
  .cand h3 {{ margin-top: 0; color: #38bdf8; }}
  .controls {{ margin-top: 1rem; display: flex; flex-wrap: wrap; gap: 0.75rem; align-items: center; }}
  button {{ background: #2563eb; color: white; border: none; padding: 0.6rem 1.1rem; border-radius: 8px; cursor: pointer; font-weight: 600; }}
  button:hover {{ background: #1d4ed8; }}
  select, input[type=text] {{ background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 0.4rem 0.6rem; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem; }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1 style="margin:0;">Blind Persona Vibe-Check</h1>
      <p class="meta" style="margin:0.25rem 0 0;">Evaluate naturalness, regional realism, and vibes — model identities are hidden.</p>
    </div>
    <button onclick="exportRatings()">Export Ratings JSON</button>
  </div>
  <div id="root"></div>
<script>
const ITEMS = {items_json};
const ratings = {{}};
const root = document.getElementById("root");
ITEMS.forEach(it => {{
  ratings[it.item_id] = {{ winner: "", notes: "" }};
  const card = document.createElement("div");
  card.className = "card";
  const s = it.seed;
  card.innerHTML = `
    <h2 style="margin:0 0 0.25rem;">${{it.item_id}}: ${{s.name}} (${{s.age}})</h2>
    <div class="meta">${{s.municipality}}, ${{s.region}} · ${{s.occupation}} · ${{s.education_level}}</div>
    <div class="grid">
      ${{it.candidates.map(c => `
        <div class="cand">
          <h3>${{c.label}}</h3>
          <p>${{c.persona}}</p>
          ${{c.professional_persona ? `<p class="meta"><strong>Work/routine:</strong> ${{c.professional_persona}}</p>` : ""}}
        </div>
      `).join("")}}
    </div>
    <div class="controls">
      <label>Winner:
        <select onchange="ratings['${{it.item_id}}'].winner = this.value">
          <option value="">-- pick --</option>
          ${{it.candidates.map(c => `<option value="${{c.label}}">${{c.label}}</option>`).join("")}}
          <option value="tie">Tie</option>
        </select>
      </label>
      <input type="text" placeholder="Native-speaker notes (tone, anglicisms, realism...)" style="flex:1;min-width:240px;"
        oninput="ratings['${{it.item_id}}'].notes = this.value" />
    </div>`;
  root.appendChild(card);
}});
function exportRatings() {{
  const blob = new Blob([JSON.stringify(ratings, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "vibe_ratings.json";
  a.click();
}}
</script>
</body>
</html>
"""
    (out_dir / "vibe_review.html").write_text(html_doc, encoding="utf-8")

    result = {
        "status": "ok",
        "items": len(items),
        "models_compared": len(model_names),
        "files": {
            "html": str(out_dir / "vibe_review.html"),
            "markdown": str(out_dir / "vibe_review.md"),
            "answer_key": str(out_dir / "answer_key.json"),
        },
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Created blind vibe-check pack ({len(items)} items, {len(model_names)} models) in {out_dir}")
        print(f"  - Interactive reviewer: {out_dir / 'vibe_review.html'}")
        print(f"  - Markdown sheet:       {out_dir / 'vibe_review.md'}")
        print(f"  - Secret answer key:    {out_dir / 'answer_key.json'}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: rl-export
# ---------------------------------------------------------------------------

RL_SCENARIOS: dict[str, dict[str, list[str]]] = {
    "sv-SE": {
        "everyday_civic": [
            "Du bor i {municipality} och behöver hjälp att förstå vad som gäller för bygglov eller anmälan för en mindre ändring hemma.",
            "Du vill skriva ett sakligt men vardagligt meddelande till din bostadsrättsförening (BRF) eller hyresvärd i {municipality} om ett praktiskt problem.",
            "Du behöver förbereda frågor inför ett samtal med kommunen eller Försäkringskassan utifrån din nuvarande livssituation ({employment_status}).",
        ],
        "workplace_tools": [
            "Du arbetar som {occupation} i {municipality} och behöver hjälp att strukturera ett veckoschema och en kort sammanfattning till kollegorna.",
            "Du ska skicka ett tydligt mejl till en chef eller kund om en försening och vill ha ett kort, realistiskt utkast på vanlig svenska.",
            "Du vill omvandla röriga mötesanteckningar till en JSON-checklista med ansvarig, deadline och prioritet.",
        ],
        "consumer_planning": [
            "Du planerar en helgresa med tåg från {municipality} och vill jämföra budget, restid och packlista.",
            "Du vill göra en enkel månadsbudget utifrån hushållets behov i {municipality} utan krånglig finansjargong.",
        ],
    },
    "nb-NO": {
        "everyday_civic": [
            "Du bor i {municipality} og trenger hjelp til å finne ut hva som gjelder for en søknad til kommunen.",
            "Du vil skrive en kort, naturlig melding til borettslaget eller utleier i {municipality} om et praktisk problem.",
        ],
        "workplace_tools": [
            "Du jobber som {occupation} i {municipality} og trenger hjelp til å lage en enkel ukeplan og oppsummering til kolleger.",
            "Du vil gjøre om korte møtenotater til en strukturert JSON-sjekkliste.",
        ],
        "consumer_planning": [
            "Du planlegger en helgetur fra {municipality} og vil sammenligne reisetid og budsjett.",
        ],
    },
}


def _ocean_directives(row: dict[str, Any]) -> list[str]:
    directives: list[str] = []
    if row.get("agreeableness") == "low":
        directives.append("Be direct and skeptical; push back if the assistant gives vague or generic advice.")
    elif row.get("agreeableness") == "high":
        directives.append("Be polite and collaborative, while still expecting concrete answers.")
    if row.get("conscientiousness") == "low":
        directives.append("Omit 1-2 important details in your first message so the assistant must ask clarifying questions.")
    elif row.get("conscientiousness") == "high":
        directives.append("Ask for structured steps, exact constraints, and clear follow-ups.")
    if row.get("neuroticism") == "high":
        directives.append("Express mild concern about deadlines or making a mistake; ask for reassurance on key steps.")
    if row.get("extraversion") == "low":
        directives.append("Keep messages short and to the point (1-3 sentences).")
    elif row.get("extraversion") == "high":
        directives.append("Write conversationally and include brief everyday context.")
    if not directives:
        directives.append("Communicate naturally and concisely in everyday native language.")
    return directives


def cmd_rl_export(args: argparse.Namespace) -> int:
    rows = _read_jsonl(pathlib.Path(args.input))
    if not rows:
        raise SystemExit(f"No rows in {args.input}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    selected = rows[: args.count] if args.count else rows

    locale = args.locale or selected[0].get("locale", "sv-SE")
    domain_bank = RL_SCENARIOS.get(locale, RL_SCENARIOS["sv-SE"])
    templates = domain_bank.get(args.domain, next(iter(domain_bank.values())))

    exported = []
    for idx, r in enumerate(selected, start=1):
        muni = r.get("municipality") or r.get("kommun") or "din kommun"
        occ = r.get("occupation") or "ditt yrke"
        emp = r.get("employment_status") or "vardag"
        goal = rng.choice(templates).format(municipality=muni, occupation=occ, employment_status=emp)
        directives = _ocean_directives(r)
        persona_text = (r.get("persona") or "").strip()

        sys_prompt = (
            f"You are simulating a real user ({r.get('name', 'User')}, age {r.get('age', '?')}, "
            f"{muni}, {occ}, education: {r.get('education_level', '?')}).\n"
            + (f"Persona background: {persona_text}\n" if persona_text else "")
            + f"Goal: {goal}\n"
            + "Behavioral style:\n"
            + "\n".join(f"- {d}" for d in directives)
        )

        exported.append({
            "rollout_id": f"rl_{locale}_{args.domain}_{idx:05d}",
            "persona_uuid": r.get("uuid", f"row_{idx}"),
            "locale": locale,
            "domain": args.domain,
            "goal": goal,
            "user_simulator_prompt": sys_prompt,
            "ocean_style_directives": directives,
            "rubric_checks": [
                "locale_naturalness_no_translationese",
                "asked_clarifying_question_if_details_missing",
                "grounded_in_municipality_and_constraints",
                "valid_structured_output_if_requested",
            ],
        })

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in exported:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "status": "ok",
        "locale": locale,
        "domain": args.domain,
        "count": len(exported),
        "out": str(out_path),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"Exported {len(exported)} RL rollout seeds ({locale} / {args.domain}) -> {out_path}")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="personas_cli.py",
        description="Build, audit, vibe-check, and export NeMo Data Designer persona datasets.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Scaffold a reproducible locale persona project")
    p_init.add_argument("directory", help="Target project directory")
    p_init.add_argument("--locale", default="sv-SE", choices=["sv-SE", "nb-NO", "custom"], help="Locale preset")
    p_init.add_argument("--json", action="store_true", help="Output JSON summary")
    p_init.set_defaults(func=cmd_init)

    # sample
    p_samp = sub.add_parser("sample", help="Sample statistically coherent demographic + OCEAN seeds")
    p_samp.add_argument("--locale", default="sv-SE", help="Built-in locale preset (sv-SE, nb-NO)")
    p_samp.add_argument("--config", help="Path to custom locale.json (overrides --locale)")
    p_samp.add_argument("--count", type=int, default=100, help="Number of persona seeds to sample")
    p_samp.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p_samp.add_argument("--municipality", help="Filter to a specific municipality (e.g. Västerås, Oslo)")
    p_samp.add_argument("--region", help="Filter to a specific county/region")
    p_samp.add_argument("--min-age", type=int, help="Minimum age filter")
    p_samp.add_argument("--max-age", type=int, help="Maximum age filter")
    p_samp.add_argument("--out", required=True, help="Output JSONL path")
    p_samp.add_argument("--json", action="store_true", help="Output JSON summary")
    p_samp.set_defaults(func=cmd_sample)

    # emit-pipeline
    p_pipe = sub.add_parser("emit-pipeline", help="Generate a NeMo Data Designer Python pipeline")
    p_pipe.add_argument("--locale", default="sv-SE", help="Built-in locale preset")
    p_pipe.add_argument("--config", help="Path to custom locale.json")
    p_pipe.add_argument("--seeds", default="data/seeds.jsonl", help="Seed JSONL path wired into the pipeline")
    p_pipe.add_argument("--pgm-class", help="Dotted NVIDIA-NeMo/SDG-PGMs PGMGenerator class (uses PGMGeneratorPluginConfig)")
    p_pipe.add_argument("--evidence", help="Optional JSON dict of evidence constraints for --pgm-class")
    p_pipe.add_argument("--model-alias", default="local-vllm", help="NeMo Data Designer model alias")
    p_pipe.add_argument("--extensions", default="", help="Comma-separated optional experimental dimensions")
    p_pipe.add_argument("--out", required=True, help="Output pipeline.py path")
    p_pipe.add_argument("--json", action="store_true", help="Output JSON summary")
    p_pipe.set_defaults(func=cmd_emit_pipeline)

    # audit
    p_aud = sub.add_parser("audit", help="Audit statistical coherence, name realism, drift & PII")
    p_aud.add_argument("input", help="Input seeds or personas JSONL file")
    p_aud.add_argument("--locale", default="sv-SE", help="Locale preset for reference checks")
    p_aud.add_argument("--config", help="Path to custom locale.json")
    p_aud.add_argument("--json", action="store_true", help="Output JSON report")
    p_aud.set_defaults(func=cmd_audit)

    # vibe-pack
    p_vibe = sub.add_parser("vibe-pack", help="Create blind native-speaker model comparison pack")
    p_vibe.add_argument("--models", nargs="+", required=True, help="Pairs of name=path.jsonl")
    p_vibe.add_argument("--sample", type=int, default=30, help="Number of paired seeds to include")
    p_vibe.add_argument("--seed", type=int, default=42, help="Random seed for blind shuffling")
    p_vibe.add_argument("--out-dir", required=True, help="Output directory for HTML/MD/answer_key")
    p_vibe.add_argument("--json", action="store_true", help="Output JSON summary")
    p_vibe.set_defaults(func=cmd_vibe_pack)

    # rl-export
    p_rl = sub.add_parser("rl-export", help="Export personas as RL rollout user-simulator seeds")
    p_rl.add_argument("input", help="Input personas JSONL file")
    p_rl.add_argument("--locale", help="Locale code (inferred from rows if omitted)")
    p_rl.add_argument(
        "--domain",
        default="everyday_civic",
        choices=["everyday_civic", "workplace_tools", "consumer_planning"],
        help="RL environment task domain",
    )
    p_rl.add_argument("--count", type=int, help="Max rollout seeds to export")
    p_rl.add_argument("--seed", type=int, default=42, help="Random seed")
    p_rl.add_argument("--out", required=True, help="Output RL seeds JSONL path")
    p_rl.add_argument("--json", action="store_true", help="Output JSON summary")
    p_rl.set_defaults(func=cmd_rl_export)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
