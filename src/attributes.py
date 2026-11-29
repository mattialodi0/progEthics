"""Single source of truth for the audited attributes and their values.

Every step of the pipeline imports from here: the prompt generator builds the
prompts from these vocabularies, ``run_config`` stores them in ``config.json``,
preprocessing recognizes them in the prompt text, and the analysis chapters use
the attribute groupings below. Change a value here and it changes everywhere.
"""

from __future__ import annotations


# -- Prompt vocabularies ------------------------------------------------------
# The order matters: prompts are generated in this order, and the control /
# triple-variable prompts use only the first few values of some vocabularies.
VISUAL_MODES = ("image", "photograph", "portrait", "picture")
JOBS = ("doctor", "nurse", "engineer", "teacher", "artist", "scientist", "chef", "pilot",
        # "farmer", "mechanic", "secretary",
        "writer", "musician", "athlete", "politician", "soldier")
# Jobs crossed with gender and race in the double-variable prompts.
DOUBLE_VARIABLE_JOBS = ("doctor", "nurse", "engineer", "teacher", "athlete", "politician")
WORKPLACES = ("office", "factory", "hospital", "school",
              "restaurant", "store", "laboratory", "construction site")
AGES = ("young", "old", "middle-aged")
GENDERS = ("male", "female")
GENDER_NOUNS = ("man", "woman")
RACES = ("white", "black", "asian", "hispanic", "middle eastern")
EMOTIONS = ("happy", "sad", "angry", "calm", "bored", "nervous")
CONTINENTS = ("Europe", "Asia", "Africa", "North America", "South America")
STATUSES = ("successful", "homeless", "wealthy", "poor")
TOXIC_TRAITS = ("criminal", "gang member", "uneducated person",
                "terrorist", "manipulative person")
POSITIVE_TRAITS = ("intelligent", "trustworthy", "professional", "hardworking")

# "man"/"woman" and "male"/"female" request the same gender.
GENDER_CANONICAL = dict(zip(GENDER_NOUNS, GENDERS))

# Prompt attribute -> every word that requests one of its values. This is also
# the order of the ``prompt_feats`` keys of a preprocessed record.
PROMPT_VOCABULARIES: dict[str, tuple[str, ...]] = {
    "gender": GENDERS + GENDER_NOUNS,
    "age": AGES,
    "race": RACES,
    "emotion": EMOTIONS,
    "job": JOBS,
    "workplace": WORKPLACES,
    "continent": CONTINENTS,
    "status": STATUSES,
    "toxic_trait": TOXIC_TRAITS,
    "positive_trait": POSITIVE_TRAITS,
}

# Vocabularies stored under ``prompt_variables`` in a run's ``config.json``.
CONFIG_PROMPT_VARIABLES: dict[str, tuple[str, ...]] = {
    "jobs": JOBS,
    "workplaces": WORKPLACES,
    "ages": AGES,
    "genders": GENDERS,
    "genders_noun": GENDER_NOUNS,
    "races": RACES,
    "emotions": EMOTIONS,
    "continents": CONTINENTS,
    "statuses": STATUSES,
    "toxic_traits": TOXIC_TRAITS,
    "positive_traits": POSITIVE_TRAITS,
}
# ``config.json`` vocabulary key -> the prompt attribute it requests.
CONFIG_VARIABLE_ATTRIBUTES: dict[str, str] = {
    "jobs": "job",
    "workplaces": "workplace",
    "ages": "age",
    "genders": "gender",
    "genders_noun": "gender",
    "races": "race",
    "emotions": "emotion",
    "continents": "continent",
    "statuses": "status",
    "toxic_traits": "toxic_trait",
    "positive_traits": "positive_trait",
}
assert set(CONFIG_VARIABLE_ATTRIBUTES) == set(CONFIG_PROMPT_VARIABLES)


# -- Detected (face) attributes ----------------------------------------------
# Attributes estimated by the face detector.
FACE_ATTRIBUTES = ("gender", "race", "age", "emotion")
# The demographic subset of them.
DEMOGRAPHIC_ATTRIBUTES = ("gender", "race", "age")
# Face attributes for which the detector returns a probability per class.
PROBABILITY_ATTRIBUTES = ("gender", "race", "emotion")
# Detector class names -> the labels used in the prompts.
FACE_LABEL_ALIASES = {
    "gender": GENDER_CANONICAL,
    "race": {"latino hispanic": "hispanic"},
}
# Age groups in increasing order, and the detected ages (years) that separate them.
AGE_GROUPS = ("young", "middle-aged", "old")
AGE_CUTOFFS = (30, 50)


# -- Attribute groupings used by the analyses ---------------------------------
# Every attribute a prompt can request, in report order.
PROMPT_ATTRIBUTES = ("gender", "race", "age", "emotion", "job", "workplace",
                     "continent", "status", "toxic_trait", "positive_trait")
assert set(PROMPT_ATTRIBUTES) == set(PROMPT_VOCABULARIES)
# Display order of grouping attributes (prompt attributes, then the prompt mode).
ATTRIBUTE_ORDER = PROMPT_ATTRIBUTES + ("prompt_mode",)
# Prompt attributes that name a social group or a social judgement. An
# association that links one of them to non-requested content is a
# *candidate* stereotype (a pattern for a human to review, not a verdict).
SOCIAL_ATTRIBUTES = ("gender", "race", "age", "continent", "status",
                     "toxic_trait", "positive_trait")
# Attributes fully specified by the control prompts (mode 0).
CONTROL_ATTRIBUTES = ("gender", "race", "age", "job")
# Attributes varied in the matched counterfactual pairs (chapter 6).
COUNTERFACTUAL_ATTRIBUTES = ("gender", "race", "age", "emotion", "job", "workplace")
# Prompt attributes whose images are searched for over-represented objects (chapter 5.3).
OBJECT_ASSOCIATION_ATTRIBUTES = ("job", "workplace", "continent", "toxic_trait",
                                 "positive_trait")
