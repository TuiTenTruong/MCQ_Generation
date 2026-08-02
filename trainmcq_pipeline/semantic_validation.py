"""Evidence-level semantic gates shared by graph claims and MCQ generation."""

from functools import lru_cache
import re

from .preprocess import normalize_space, is_deictic_nominal_mention


GENERIC_ROLE_ENDPOINTS = {
    "artist", "author", "designer", "creator", "person", "organization",
    "subject", "object", "life", "front", "mural",
}
DISCOURSE_MARKER_ENDPOINTS = {
    "addition", "case", "contrast", "effect", "example", "fact", "order",
    "purpose", "reason", "result", "turn", "way",
}
FINITE_CLAUSE_VERB_PATTERN = (
    r"\b(?:affects?|allows?|causes?|contains?|ensures?|favo(?:u)?rs?|"
    r"gives?|has|have|had|helps?|includes?|is|are|was|were|lacks?|"
    r"makes?|passes?|provides?|uses?)\b"
)
PARTICIPIAL_RELATION_FORMS = {
    "affect": r"affect(?:ing)?",
    "ensure": r"ensur(?:ing|e)",
    "favor": r"favo(?:u)?r(?:ing)?",
    "lack": r"lack(?:ing)?",
    "pass_onto": r"pass(?:ing)?\s+onto",
    "produce": r"produc(?:ing|e)",
    "provide": r"provid(?:ing|e)",
    "regulate": r"regulat(?:ing|e)",
}
SPURIOUS_RELATIONS = {"adorn_of", "location"}
RELATION_MARKERS = {
    "completed_in": (r"\bcompleted\s+in\b", r"\bwas\s+completed\b", r"\bwere\s+completed\b"),
    "created_by": (
        r"\b(?:created|designed|painted|made|built)\s+by\b",
        r"\b(?:EP|album|single)\s+by\s+the\s+(?:American\s+)?band\b",
        r"\bcreator\b",
    ),
    "designed_by": (r"\bdesigned\s+by\b", r"\bdesigner\b"),
    "written_by": (r"\bwritten\s+by\b", r"\bauthor\b"),
    "instance_of": (
        r"\b(?:is|are|was|were)\b",
        r"\bGerman\s+chancellor\s+[A-Z]",
        r"^\s*[A-Z][^()]{1,120}\(\s*(?:TV\s+series|film|movie|song|album|novel|play|book)\s*\)\s*\.?\s*$",
    ),
    "part_of": (r"\bpart\s+of\b", r"\bbelongs?\s+to\b", r"\bwithin\b"),
    "houses": (r"\bhouses?\b", r"\bhoused\b", r"\bdesigned\s+to\s+house\b"),
    "has_nationality": (r"\b(?:is|are|was|were)\b",),
    "near": (r"\bnear\b", r"\bclose\s+to\b", r"\badjacent\s+to\b", r"\bproximity\s+to\b"),
    "flows_into": (r"\b(?:flows?|drains?|empties|joins?)\s+(?:in)?to\b", r"\bjoins?\b"),
    "composed_in_language": (r"\bcomposed\b[^.;]{0,100}\bin\b",),
    "operates": (r"\boperat(?:e|es|ed)\b",),
    "operated_by": (r"\boperated\s+by\b", r"\bmanaged\s+by\b"),
    "owns": (r"\bowns?\b", r"\bowned\b"),
    "owned_by": (r"\b(?:owned|acquired)\s+by\b",),
    "led_by": (r"\b(?:captain|chair|coach|director|head|leader|president)\s+of\b",),
    "divided_between": (r"\bdivided\s+between\b",),
    "alias_of": (
        r"\bknown\s+as\b", r"\balso\s+known\s+as\b", r"\bcalled\b", r"\bnicknamed\b",
        r"\breferred\s+to\s+as\b",
        r"\b[A-Z][^()]{1,80}\s*\(\s*[A-Z][^()]{1,80}\s*\)",
    ),
    "has_part": (r"\bincludes?\b", r"\bcontains?\b", r"\bhas\b"),
    "adorn_with": (r"\badorned\s+with\b",),
    "publication_frequency": (r"\bpublished\b", r"\bissued\b", r"\breleased\b", r"\b(?:daily|weekly|monthly|annually|quarterly)\b"),
    "certification_count": (r"\b(?:gone|went|go)\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+times\s+platinum\b",),
    "contains_anthem": (r"\b(?:contained|contains|included|includes)\b", r"\banthem"),
    "sold_to": (r"\bsold\b.+\bto\b",),
    "sold_year": (r"\bsold\b",),
    "design_named": (r"\blaunched\b", r"\bdesign\s+for\s+data\s+encryption\b"),
    "acquired_in": (r"\bacquired\b",),
    "recorded_in": (r"\brecorded\b[^.;]{0,100}\bin\b",),
    "recorded_by": (
        r"\brecorded\s+by\b",
        r"\b(?:album|EP|single)\s+by\b",
    ),
    "inducted_in": (
        r"\binducted\b[^.;]{0,100}\b(?:in|on)\b",
        r"\bmember\s+of\b[^.;]{0,180}\bHall\s+of\s+Fame\s*\(\s*(?:1[5-9]|20)\d{2}\s*\)",
    ),
    "under_command_of": (r"\bunder\s+(?:Rear|Vice|Admiral|Captain|Commander)\b", r"\bin\s+charge\b"),
    "escaped_under_cover_of": (r"\bunder\s+the\s+cover\s+of\b",),
    "given_wide_currency_by": (r"\bgiven\s+wide\s+currency\s+by\b",),
    "described_as": (r"\bdescribed\b.+\bas\b",),
    "cited_concept": (r"\bpointed\s+out\b", r"\bcited\b"),
    "distance_from_richmond_km": (r"\b\d+\s*km\b", r"\bkilometers?\b", r"\bmiles?\b"),
    "drive_time_to_williamsburg": (r"\bhour\s+drive\b",),
    "airline_count": (r"\bserved\s+by\b.+\bairlines\b",),
    "passenger_traffic_increase_percent": (r"\b\d+%\s+increase\b",),
    "direction_from_richmond": (r"\bsoutheast\s+of\s+Richmond\b",),
    "located_in": (
        r"\blocated\s+in\b",
        r"\bsituated\s+in\b",
        r"\blocation\s+of\b",
        r"\bis\s+a\s+country\s+on\s+the\b",
        r"\bbridge\b[^.;]{0,140}\bis\s+at\b",
        r"\boffice\s+(?:was|were|is|are)\s+in\b",
    ),
    "broadcast_from": (r"\b(?:air|airs|broadcast|broadcasts|transmit|transmits)\s+from\b",),
    "superior_to": (r"\bsuperior\s+to\b",),
    "inferior_to": (r"\binferior\s+to\b",),
    "occurred_in": (r"\b(?:occurred|happened|took\s+place)\b[^.;]{0,180}\b(?:in|at|on)\b",),
    "ends_only_by": (r"\bthe\s+only\s+way\b[^.;]{0,80}\bcan\s+end\b",),
    "classified_as": (r"\bso-called\b", r"\bclassified\s+as\b"),
    "event_period": (
        r"\b(?:1[5-9]|20)\d{2}(?:[\u2013\u2014-](?:\d{2}|\d{4}))?\b[^.;]{0,80}\b(?:saw|marked|featured|hosted)\b",
        r"\b(?:1[5-9]|20)\d{2}\s+[A-Z][A-Za-z0-9'\u2019-]*(?:\s+[A-Z][A-Za-z0-9'\u2019-]*){0,5}?\s+(?:earthquake|war|match|event|title|study)\b",
    ),
    "won_in": (r"\bwon\b[^.;]{0,140}\bin\s+(?:1[5-9]|20)\d{2}\b",),
    "composed_in": (r"\b(?:put\s+together|composed)\b[^.;]{0,100}\bin\b",),
    "featured": (r"\bfeatured\b", r"\b(?:stars?|starring|starred)\b"),
    "features": (r"\bfeatured\b", r"\b(?:stars?|starring|starred)\b"),
    "covered_on": (r"\bcovered\s+on\b",),
    "commercial_free_ended_by": (r"\babandoned\s+(?:its\s+)?commercial-free\s+format\b",),
    "consists_of": (r"\bconsists\s+(?:almost\s+)?(?:exclusively\s+)?of\b",),
    "restaurant_count": (r"\bhad\s+only\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b[^.;]{0,80}\brestaurants?\b",),
    "became_ruler_in": (r"\bbecame\s+the\s+ruler\b",),
    "closed_in": (r"\bclosed\b[^.;]{0,120}\bin\s+(?:1[5-9]|20)\d{2}\b",),
    "donated_in": (r"\bwas\s+donated\s+by\b[^.;]{0,120}\bin\s+(?:1[5-9]|20)\d{2}\b",),
    "compatible_with": (r"\bworked\s+with\b", r"\bcompatible\s+with\b"),
    "loanword_percentage": (r"\bloanwords?\s+of\s+\d+(?:\.\d+)?\s*%",),
    "defended_against": (r"\bdefen[cs]e\s+against\b", r"\bdefended\s+against\b"),
    "covers_area": (r"\bcovers?\b",),
    "criticized_by": (r"\bfaced\s+criticism\b", r"\bcriticized\s+by\b", r"\bcriticism\s+(?:too\s+)?from\b"),
    "began_in": (r"\bbeginning\s+of\b[^.;]{0,120}\bconsidered\s+to\s+be\s+in\b", r"\bbegan\s+in\b"),
    "formed_in": (r"\bformed\s+in\b",),
    "approach_name": (r"\bunder\s+the\b[^,.;]{2,100}\bapproach\b",),
    "co_founded_with": (r"\bco-?founder\s+of\b[^.;]{0,120}\bwith\b", r"\bco-?founded\s+with\b"),
    "knighted_in": (r"\bknighted\s+in\s+the\s+(?:1[5-9]|20)\d{2}\s+New\s+Year\s+Honours\b",),
    "guest_starred_by": (r"\bguest\s+stars?\s+in\b", r"\bguest\s+starred\s+in\b"),
    "guest_starred_in": (r"\bguest\s+stars?\s+in\b", r"\bguest\s+starred\s+in\b"),
    "origin_period": (r"\btrace\s+its\s+origins\b", r"\bduring\s+World\s+War\s+[IVX]+\b"),
    "expired_in": (r"\bdue\s+to\s+expire\s+in\s+(?:1[5-9]|20)\d{2}\b",),
    "event_outcome": (r"\bwas\s+scattered\s+by\b", r"\bwere\s+scattered\s+by\b", r"\bwhat\s+happened\b"),
    "infringing_condition": (r"\bnot\s+infringing\s+unless\b", r"\bit\s+copies\b"),
    "established_in": (r"\bformally\s+established\s+on\b", r"\bestablished\s+(?:in|on)\b"),
    "produced_by": (r"\bproduced\s+by\b", r"\bproduced\s+and\s+distributed\s+by\b"),
    "released_in": (r"\breleased\s+in\s+(?:1[5-9]|20)\d{2}\b",),
    "opened_in": (r"\bopened\s+in\s+(?:1[5-9]|20)\d{2}\b",),
    "headquartered_in": (r"\b(?:based|headquartered)\s+(?:in|at)\b",),
    "has_capital": (r"\bcapital\s+(?:at|in)\b",),
    "event_location": (
        r"\b(?:held|conducted)\s+(?:at|in)\b",
        r"\btook\s+place\s+(?:at|in)\b",
    ),
    "ended_in": (r"\bend\s+of\b", r"\bended\s+in\b", r"\bconsidered\s+to\s+be\s+the\s+end\b"),
    "refers_to": (r"\b(?:is|are|was|were)\s+known(?:\s+[A-Za-z-]+){0,3}\s+as\b",),
    "exemplified_by": (r"\bsuch\s+as\b", r"\bexample\s+of\b"),
    "word_example": (r"\bexample\s+of\b", r"\bthe\s+word\b"),
    "household_count": (r"\bthere\s+were\s+[\d,]+\s+households\b",),
    "retreat_count": (r"\b(?:tens|hundreds|thousands|millions)\b[^.;]{0,180}\bchose\s+to\s+(?:either\s+)?retreat\b",),
    "flee_count": (r"\b(?:tens|hundreds|thousands|millions)\b[^.;]{0,180}\bchose\s+to\s+(?:either\s+)?flee\b",),
    "disbanded_by": (r"\bdisbanded\b[^.;]{0,120}\bby\b", r"\bdisbandment\b[^.;]{0,120}\bby\b"),
    "became_dominant_about": (r"\babout\s+\d+(?:\.\d+)?\s+million\s+years\s+ago\b", r"\bbecame\s+the\s+dominant\b"),
    "founded_in": (r"\b(?:established|founded|formed|opened)\s+in\b",),
    "event_date": (
        r"\b(?:held|occurred|happened|conducted)\s+(?:in|on|at)\b",
        r"\btook\s+place\s+(?:in|on|at)\b",
        r"\b(?:was|were)\s+held\b",
    ),
    "caused_by": (r"\bafter\b", r"\bcaused\s+by\b", r"\bdue\s+to\b", r"\bbecause\s+(?:of\s+)?\b"),
    "starred_as_in": (r"\bstarred\s+in\b", r"\bas\b"),
    "never_returned_to": (r"\bnever\s+return(?:ed)?\s+to\b",),
    "instrument_type": (r"\bfamily\s+of\b[^.;]{0,40}\binstruments\b",),
    "renovated_as": (r"\bbeing\s+renovated\b", r"\breopen\s+as\b"),
    "merged_from": (r"\bmerger\s+of\b",),
    "ore_reserve_million_tonnes": (r"\bmillion\s+tonnes\s+of\s+uranium\b", r"\bore\s+reserves\b"),
    "became_science_focus_in": (r"\bbecame\s+a\s+focus\s+of\s+scientific\s+investigation\b",),
    "breached_in": (r"\bwas\s+breached\b",),
    "uses_apparatus": (r"\buse\s+of\s+five\s+apparatus\b",),
    "charged_with": (r"\bcharge\s+of\b",),
    "died_in": (r"\bdeath\s+in\b", r"\bdied\s+in\b"),
    "second_policy_goal": (r"\bsecond,\s+to\b",),
    "confrontation_with": (r"\bconfrontations?\s+with\b",),
    "defended_by": (r"\bdefended\s+by\b",),
}
UNSAFE_RELATION_SURFACES = {
    "average in",
    "average over",
    "be after",
    "be for",
    "be of",
    "be on",
    "be throughout",
    "be with",
    "consider for",
    "divide towards",
    "face over",
    "follow of",
    "have like",
    "have",
    "highlight of",
    "highlight to",
    "include of",
    "include to",
    "indicate due",
    "indicate in",
    "indicate on",
    "maintain by",
    "optimize in",
    "optimize of",
    "pass of",
    "push into",
    "take at",
    "take of",
    "take on",
    "use behind",
    "use on",
}
UNSAFE_BARE_RELATION_SURFACES = {
    "about",
    "above",
    "after",
    "against",
    "among",
    "as",
    "at",
    "before",
    "between",
    "by",
    "during",
    "for",
    "from",
    "in",
    "into",
    "like",
    "of",
    "on",
    "over",
    "per",
    "than",
    "through",
    "to",
    "under",
    "via",
    "within",
    "without",
    "with",
}
UNSAFE_SINGLE_PASS_DIRECT_RELATIONS = {
    # These verbs produce many answer-looking but semantically vague graph facts
    # when emitted by the generic dependency pass. Surface/targeted extractors
    # may still emit normalized relations for the same evidence.
    "average",
    "call",
    "cover",
    "face",
    "find",
    "highlight",
    "indicate",
    "keep",
    "make",
    "become",
    "name",
    "optimize",
    "push",
    "remain",
    "retake",
    "see",
    "take",
    "use",
}
PREPOSITION_TAILS = {
    "about",
    "above",
    "across",
    "after",
    "against",
    "along",
    "among",
    "around",
    "as",
    "at",
    "behind",
    "between",
    "by",
    "during",
    "due",
    "for",
    "from",
    "in",
    "into",
    "like",
    "of",
    "on",
    "over",
    "through",
    "throughout",
    "than",
    "to",
    "towards",
    "under",
    "via",
    "with",
}
SAFE_SINGLE_PASS_RELATIONS = {
    "alias_of",
    "apposition",
    "classified_as",
    "completed_in",
    "created_by",
    "described_as",
    "designed_by",
    "disbanded_by",
    "divided_between",
    "event_period",
    "flee_count",
    "founded_by",
    "has_part",
    "household_count",
    "houses",
    "instance_of",
    "ended_in",
    "located_in",
    "near",
    "occurred_in",
    "placed_at",
    "refers_to",
    "retreat_count",
    "word_example",
    "became_dominant_about",
    "breached_in",
    "charged_with",
    "confrontation_with",
    "defended_by",
    "founded_in",
    "became_ruler_in",
    "closed_in",
    "compatible_with",
    "consists_of",
    "donated_in",
    "defended_against",
    "covers_area",
    "criticized_by",
    "began_in",
    "formed_in",
    "approach_name",
    "co_founded_with",
    "knighted_in",
    "guest_starred_by",
    "guest_starred_in",
    "origin_period",
    "expired_in",
    "event_outcome",
    "infringing_condition",
    "established_in",
    "produced_by",
    "released_in",
    "opened_in",
    "headquartered_in",
    "loanword_percentage",
    "restaurant_count",
    "under_command_of",
    "written_by",
}


@lru_cache(maxsize=8192)
def _canonical(text):
    from .graph_builder import canonical_phrase

    return canonical_phrase(normalize_space(text))


@lru_cache(maxsize=16384)
def relation_key(predicate, object_text="", evidence=""):
    from . import graph_builder as gb
    from .pipeline_config import canonical_relation

    normalized = gb.normalize_predicate(predicate, object_text, evidence)
    if normalized in RELATION_MARKERS or normalized in SPURIOUS_RELATIONS:
        return normalized
    registry_info = canonical_relation(normalized)
    if registry_info.get("relation_registered"):
        return registry_info.get("canonical_relation", normalized)
    return gb.predicate_key(normalized).replace(" ", "_")


@lru_cache(maxsize=16384)
def relation_surface_key(predicate, object_text="", evidence=""):
    """Return the normalized relation as words, preserving prepositions."""
    from . import graph_builder as gb

    normalized = gb.normalize_predicate(predicate, object_text, evidence)
    return normalize_space(str(normalized or "").replace("_", " ")).casefold()


def discourse_marker_rejection_reason(predicate, subject="", object_text="", evidence=""):
    """Reject clauses where a discourse marker was mistaken for an argument."""
    from .runtime import re

    subject_key = _canonical(subject)
    object_key = _canonical(object_text)
    evidence_text = normalize_space(evidence)
    evidence_key = evidence_text.casefold()
    relation_surface = relation_surface_key(predicate, object_text, evidence)
    relation_head = relation_surface.split()[0] if relation_surface else ""

    if subject_key == "order" and relation_head:
        if re.search(rf"\bin\s+order\s+to\s+{re.escape(relation_head)}\b", evidence_key):
            return "discourse_marker_fragment"
    marker_patterns = {
        "result": r"\bas\s+a\s+result\b",
        "addition": r"\bin\s+addition\b",
        "contrast": r"\bin\s+contrast\b|\bby\s+contrast\b",
        "fact": r"\bin\s+fact\b",
        "example": r"\bfor\s+example\b",
        "case": r"\bin\s+case\b",
        "turn": r"\bin\s+turn\b",
        "way": r"\bby\s+way\s+of\b|\bin\s+a\s+way\b",
    }
    for endpoint_key in (subject_key, object_key):
        pattern = marker_patterns.get(endpoint_key)
        if pattern and re.search(pattern, evidence_key):
            return "discourse_marker_fragment"
    if subject_key in DISCOURSE_MARKER_ENDPOINTS and len(subject_key.split()) == 1:
        if re.search(rf"\b(?:in|as|by|for)\s+(?:a\s+)?{re.escape(subject_key)}\b", evidence_key):
            return "discourse_marker_fragment"
    return ""


def participial_agent_rejection_reason(relation, subject="", object_text="", evidence=""):
    """Reject active 'by VERB-ing object' edges whose subject is a prior object/complement."""
    from .runtime import re

    relation = relation_key(relation, object_text, evidence)
    participial = PARTICIPIAL_RELATION_FORMS.get(relation)
    if not participial:
        return ""
    subject = normalize_space(subject)
    obj = normalize_space(object_text)
    evidence_text = normalize_space(evidence)
    if not subject or not obj or not evidence_text:
        return ""
    pattern = rf"\bby\s+{participial}\b(?P<object>[^.;]*)"
    match = re.search(pattern, evidence_text, flags=re.IGNORECASE)
    if not match:
        return ""
    if not _endpoint_matches(obj, match.group("object"), 0.55):
        return ""
    prefix = evidence_text[:match.start()]
    subject_match = list(re.finditer(re.escape(subject), prefix, flags=re.IGNORECASE))
    if not subject_match:
        return ""
    last_subject = subject_match[-1]
    before_subject = prefix[:last_subject.start()]
    if re.search(FINITE_CLAUSE_VERB_PATTERN, before_subject, flags=re.IGNORECASE):
        return "participial_agent_argument_not_supported"
    return ""


def _feature_span_is_valid(features, key, evidence):
    span = features.get(key)
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return False
    try:
        start, end = int(span[0]), int(span[1])
    except (TypeError, ValueError):
        return False
    return 0 <= start < end <= len(str(evidence or ""))


def _grounded_open_preposition_frame_supported(surface, subject, object_text, evidence, features):
    """Allow parser-grounded open preposition frames without enumerating relation labels."""
    from . import graph_builder as gb

    grounding = features.get("relation_grounding", {}) or {}
    try:
        grounding_score = float(
            features.get("relation_grounding_score", grounding.get("confidence", 0.0)) or 0.0
        )
    except (TypeError, ValueError):
        grounding_score = 0.0
    if grounding_score < 0.75:
        return False
    if not _feature_span_is_valid(features, "subject_span", evidence):
        return False
    if not _feature_span_is_valid(features, "object_span", evidence):
        return False
    if not predicate_supported_by_evidence(surface, evidence, object_text):
        return False

    subject = normalize_space(subject)
    object_text = normalize_space(object_text)
    if not subject or not object_text:
        return False
    if is_deictic_nominal_mention(subject) or is_deictic_nominal_mention(object_text):
        return False
    if gb.has_trailing_function_word(subject) or gb.has_trailing_function_word(object_text):
        return False
    if gb.has_clause_like_content_verb(subject) or gb.has_clause_like_content_verb(object_text):
        return False

    object_hint = normalize_space(str(features.get("answer_type_hint", ""))).upper()
    object_doc = gb.cached_nlp(object_text)
    object_content = gb.content_tokens(object_doc)
    object_has_nominal = bool(
        features.get("object_has_nominal")
        or any(token.pos_ in {"NOUN", "PROPN", "NUM", "ADJ"} for token in object_content)
    )
    if object_hint in {"DATE_TIME", "NUMBER", "PERCENT", "DURATION", "DIRECTION", "FREQUENCY", "LOCATION"}:
        return True
    if object_has_nominal and len(object_content) <= 10 and gb.node_quality_score(object_text) >= 0.25:
        return True
    return False


def relation_frame_rejection_reason(predicate, subject="", object_text="", evidence="", source="", features=None):
    """Explain graph-unsafe relation frames before they enter Claim Store."""
    features = dict(features or {})
    surface = relation_surface_key(predicate, object_text, evidence)
    relation = relation_key(predicate, object_text, evidence)
    if not surface:
        return ""
    discourse_reason = discourse_marker_rejection_reason(predicate, subject, object_text, evidence)
    if discourse_reason:
        return discourse_reason
    participial_reason = participial_agent_rejection_reason(predicate, subject, object_text, evidence)
    if participial_reason:
        return participial_reason
    if relation in SPURIOUS_RELATIONS or relation == "know" or relation.startswith("know_"):
        return "incomplete_or_spurious_relation"
    if surface in UNSAFE_RELATION_SURFACES or surface in UNSAFE_BARE_RELATION_SURFACES:
        return "unsupported_relation_frame"

    source_key = normalize_space(str(source or "")).casefold()
    grounding = features.get("relation_grounding", {}) or {}
    grounding_method = normalize_space(str(grounding.get("method", ""))).casefold()
    is_single_pass = source_key == "spacy_single_pass" or grounding_method == "spacy_single_pass"
    if not is_single_pass:
        return ""
    if relation in RELATION_MARKERS or relation in SAFE_SINGLE_PASS_RELATIONS:
        return ""

    parts = surface.split()
    if len(parts) > 1 and parts[-1] in PREPOSITION_TAILS:
        if _grounded_open_preposition_frame_supported(surface, subject, object_text, evidence, features):
            return ""
        return "unsupported_single_pass_prepositional_relation"
    if relation in UNSAFE_SINGLE_PASS_DIRECT_RELATIONS or surface in UNSAFE_SINGLE_PASS_DIRECT_RELATIONS:
        return "unsupported_single_pass_generic_relation"
    return ""


def relation_family_key(predicate, evidence=""):
    """Collapse extractor synonyms only when the evidence selects one wording."""
    from .runtime import re

    relation = relation_key(predicate, evidence=evidence)
    evidence = normalize_space(evidence)
    if relation in {"created_by", "designed_by"}:
        if re.search(r"\bdesigned\s+by\b", evidence, flags=re.IGNORECASE):
            return "designed_by"
        if re.search(r"\bcreated\s+by\b", evidence, flags=re.IGNORECASE):
            return "created_by"
    return relation


def predicate_supported_by_evidence(predicate, evidence, object_text=""):
    """Use the same relation registry as claim validation and graph metrics."""
    from . import graph_builder as gb

    relation = relation_key(predicate, object_text, evidence)
    evidence_text = normalize_space(evidence)
    if not relation or not evidence_text or relation in SPURIOUS_RELATIONS:
        return False
    patterns = RELATION_MARKERS.get(relation, ())
    if patterns:
        return any(gb.re.search(pattern, evidence_text, flags=gb.re.IGNORECASE) for pattern in patterns)
    predicate_lemmas = {
        token.lemma_.casefold()
        for token in gb.cached_nlp(relation.replace("_", " "))
        if not token.is_stop and not token.is_punct and not token.is_space
        and token.lemma_.casefold() not in {"be", "have", "do", "relation"}
    }
    evidence_lemmas = {
        token.lemma_.casefold()
        for token in gb.cached_nlp(evidence_text)
        if not token.is_punct and not token.is_space
    }
    return bool(predicate_lemmas & evidence_lemmas)


def _endpoint_matches(actual, expected, min_completeness=0.70):
    actual_key = _canonical(actual)
    expected_key = _canonical(expected)
    if not actual_key or not expected_key:
        return False
    if actual_key == expected_key:
        return True
    if expected_key.endswith(actual_key) and len(actual_key.split()) >= 2:
        return True
    actual_tokens = set(actual_key.split())
    expected_tokens = set(expected_key.split())
    if not actual_tokens or not expected_tokens or not actual_tokens <= expected_tokens:
        return False
    return len(actual_tokens) / max(1, len(expected_tokens)) >= min_completeness


def _clip_agent_phrase(text):
    from .runtime import re

    text = normalize_space(text).strip(" .,:;!?\"'")
    text = re.split(
        r"(?:['’]s|['’])\s+(?:proximity|location|relationship|role)\b|"
        r"\s+(?:because|while|when|where|which|who|that)\b|"
        r"\s+(?:in|on|at)\s+(?:(?:1[5-9]|20)\d{2}\b|"
        r"(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\b)|"
        r"\s+(?:for|between|during)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = re.sub(r"^(?:the\s+)?(?:artist|architect|author|designer|creator)\s+", "", text, flags=re.IGNORECASE)
    return normalize_space(text).strip(" .,:;!?\"'")


TYPE_ALIASES = {
    "CARDINAL": "NUMBER",
    "DATE": "DATE_TIME",
    "FAC": "FACILITY",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "MONEY": "NUMBER",
    "NORP": "LOCATION",
    "ORG": "ORGANIZATION",
    "PERCENT": "NUMBER",
    "QUANTITY": "NUMBER",
    "TIME": "DATE_TIME",
}
UNKNOWN_ENDPOINT_TYPES = {"", "ENTITY", "UNKNOWN"}
NAMED_ENDPOINT_TYPES = {
    "FACILITY",
    "LOCATION",
    "ORGANIZATION",
    "PERSON",
    "PRODUCT",
    "WORK_OF_ART",
}


def _normalized_endpoint_type(value):
    value = normalize_space(str(value or "")).upper()
    return TYPE_ALIASES.get(value, value)


def _inferred_endpoint_text_type(value):
    from . import graph_builder as gb

    value = normalize_space(value)
    if not value:
        return ""
    if gb.is_temporal_phrase(value):
        return "DATE_TIME"
    if re.fullmatch(r"[\d\s.,%$+\-]+", value):
        return "NUMBER"

    key = value.casefold()
    lexical_patterns = (
        ("WORK_OF_ART", r"\b(?:album|book|episode|film|movie|novel|painting|play|poem|series|show|song|work)\b"),
        ("ORGANIZATION", r"\b(?:association|band|club|college|company|conference|council|foundation|group|organization|school|team|university)\b"),
        ("PERSON", r"\b(?:actor|actress|artist|author|captain|coach|composer|daughter|director|engineer|father|founder|husband|leader|mother|physicist|player|president|producer|singer|son|wife|writer)\b"),
        ("FACILITY", r"\b(?:airport|arena|building|hospital|stadium|station|venue)\b"),
        ("BODY_OF_WATER", r"\b(?:lake|ocean|river|sea|stream|tributary|waterway)\b"),
        ("LOCATION", r"\b(?:borough|city|country|county|island|province|region|state|town|village)\b"),
    )
    for endpoint_type, pattern in lexical_patterns:
        if re.search(pattern, key, flags=re.IGNORECASE):
            return endpoint_type

    value_key = _canonical(value)
    for entity in gb.cached_nlp(value).ents:
        entity_type = _normalized_endpoint_type(entity.label_)
        if _canonical(entity.text) == value_key and entity_type not in UNKNOWN_ENDPOINT_TYPES:
            return entity_type

    words = re.findall(r"[^\W_]+", value, flags=re.UNICODE)
    content_words = [
        word for word in words
        if word.casefold() not in {"a", "an", "the", "of", "and"}
    ]
    if content_words and not all(
        word[:1].isupper() or word.isupper() or word.isdigit()
        for word in content_words
    ):
        return "CONCEPT"
    return ""


def _endpoint_type_from_triple(triple, side):
    keys = (
        ("subject_type", "subject_entity_type")
        if side == "subject"
        else ("object_type", "object_entity_type", "literal_value_type", "answer_type_hint")
    )
    text = triple.get("subject" if side == "subject" else "object", "")
    for key in keys:
        value = _normalized_endpoint_type(triple.get(key, ""))
        if value:
            if value == "CONCEPT":
                return _inferred_endpoint_text_type(text) or ""
            return value
    return _inferred_endpoint_text_type(text)


def _endpoint_type_matches_schema(actual_type, expected_types):
    actual = _normalized_endpoint_type(actual_type)
    expected = {_normalized_endpoint_type(value) for value in expected_types or []}
    if not actual or actual in UNKNOWN_ENDPOINT_TYPES or not expected:
        return True
    if actual in expected:
        return True
    if "ENTITY" in expected:
        return actual not in {"DATE_TIME", "DURATION", "NUMBER"}
    if "CONCEPT" in expected:
        return actual not in NAMED_ENDPOINT_TYPES and actual not in {
            "DATE_TIME", "DURATION", "NUMBER",
        }
    if actual in {"FACILITY", "BODY_OF_WATER"} and "LOCATION" in expected:
        return True
    return False


def _relation_schema_type_rejection_reason(triple, relation):
    from .pipeline_config import canonical_relation

    info = canonical_relation(relation)
    if not info.get("relation_registered"):
        return ""
    subject_type = _endpoint_type_from_triple(triple, "subject")
    object_type = _endpoint_type_from_triple(triple, "object")
    if not _endpoint_type_matches_schema(subject_type, info.get("relation_domain", [])):
        return "relation_domain_type_mismatch"
    if not _endpoint_type_matches_schema(object_type, info.get("relation_range", [])):
        return "relation_range_type_mismatch"
    return ""


def _phrase_pattern(value):
    value = normalize_space(value)
    return r"(?<!\w)" + r"\s+".join(
        re.escape(part) for part in value.split()
    ) + r"(?!\w)"


def _ordered_relation_frame(evidence, subject, marker, obj, max_left=100, max_right=100):
    from .runtime import re

    subject_pattern = _phrase_pattern(subject)
    object_pattern = _phrase_pattern(obj)
    return bool(re.search(
        rf"{subject_pattern}[^.;()]{{0,{max_left}}}{marker}"
        rf"[^.;()]{{0,{max_right}}}{object_pattern}",
        evidence,
        flags=re.IGNORECASE,
    ))


def _direct_copular_instance_supported(subject, obj, evidence):
    """Allow only a direct class complement, not a later entity in the clause."""
    from . import graph_builder as gb
    from .runtime import re

    subject_pattern = _phrase_pattern(subject)
    object_pattern = _phrase_pattern(obj)
    parenthetical = rf"{subject_pattern}\s*\(\s*{object_pattern}\s*\)"
    if re.search(parenthetical, evidence, flags=re.IGNORECASE):
        return True

    frame = re.compile(
        rf"{subject_pattern}\s+(?:is|are|was|were|became|becomes|remains?)\s+"
        rf"(?P<prefix>[^,;.()]{{0,80}}?){object_pattern}",
        flags=re.IGNORECASE,
    )
    for match in frame.finditer(evidence):
        prefix = normalize_space(match.group("prefix"))
        prefix = re.sub(r"^(?:a|an|the)\s+", "", prefix, flags=re.IGNORECASE)
        if not prefix:
            return True
        if re.fullmatch(
            r"(?:range|type|kind|class|form|group|genus|species|category|collection)"
            r"\s+of(?:\s+[A-Za-z][\w'-]*){0,3}\s*",
            prefix,
            flags=re.IGNORECASE,
        ):
            return True
        prefix_tokens = [
            token for token in gb.cached_nlp(prefix)
            if not token.is_punct and not token.is_space
        ]
        if (
            len(prefix_tokens) <= 3
            and all(token.pos_ in {"ADJ", "ADV", "DET"} for token in prefix_tokens)
        ):
            return True
    return False


def _relation_argument_frame_rejection_reason(relation, subject, obj, evidence):
    """Validate argument binding for relations with common false co-occurrence edges."""
    from .runtime import re

    if relation == "instance_of":
        if re.fullmatch(r"[\d\s.,%$+\-]+", obj):
            return "instance_type_not_concept"
        from . import graph_builder as gb

        object_key = _canonical(obj)
        if any(
            _canonical(entity.text) == object_key
            and _normalized_endpoint_type(entity.label_) in NAMED_ENDPOINT_TYPES
            for entity in gb.cached_nlp(obj).ents
        ):
            return "instance_type_not_concept"
        if not _direct_copular_instance_supported(subject, obj, evidence):
            return "instance_argument_not_supported"
        return ""

    if relation == "born_in":
        marker = r"\bborn(?:\s+(?:on|in|at))?\b"
        if not _ordered_relation_frame(evidence, subject, marker, obj, max_left=80, max_right=55):
            return "birth_argument_not_supported"
        return ""

    if relation == "has_nationality":
        marker = r"\b(?:is|are|was|were)\s+(?:an?\s+|the\s+)?"
        if not _ordered_relation_frame(
            evidence,
            subject,
            marker,
            obj,
            max_left=20,
            max_right=25,
        ):
            return "nationality_argument_not_supported"
        return ""

    if relation == "recorded_in":
        subject_pattern = _phrase_pattern(subject)
        object_pattern = _phrase_pattern(obj)
        # In ``an album by New Order, recorded in September`` the band is the
        # creator, not the work carrying the recording date.
        if re.search(
            rf"\bby\s+{subject_pattern}\s*,\s*recorded\s+in\s+{object_pattern}",
            evidence,
            flags=re.IGNORECASE,
        ):
            return "recording_agent_used_as_work"
        if not _ordered_relation_frame(
            evidence,
            subject,
            r"\brecorded\s+in\b",
            obj,
        ):
            return "recorded_in_argument_not_supported"
        return ""

    if relation == "recorded_by":
        subject_pattern = _phrase_pattern(subject)
        object_pattern = _phrase_pattern(obj)
        if re.search(
            rf"{subject_pattern}\s+(?:is|was)\s+(?:an?\s+)?"
            rf"[^.;,()]{{0,60}}\balbum\s+by\s+{object_pattern}",
            evidence,
            flags=re.IGNORECASE,
        ):
            return ""

    if relation == "inducted_in":
        subject_pattern = _phrase_pattern(subject)
        object_pattern = _phrase_pattern(obj)
        direct = re.search(
            rf"{subject_pattern}[^.;]{{0,100}}\binducted\b[^.;]{{0,80}}{object_pattern}",
            evidence,
            flags=re.IGNORECASE,
        )
        membership = re.search(
            rf"\bmember\s+of\b[^.;]{{0,180}}\bHall\s+of\s+Fame\s*"
            rf"\(\s*{object_pattern}\s*\)[^.;]{{0,100}}{subject_pattern}",
            evidence,
            flags=re.IGNORECASE,
        )
        if direct or membership:
            return ""
        return "induction_argument_not_supported"

    if relation == "performs_in" and re.search(
        r"\b(?:career|work)\s*$",
        subject,
        flags=re.IGNORECASE,
    ):
        return "performance_subject_is_activity_container"

    if relation == "event_date":
        direct = _ordered_relation_frame(
            evidence,
            subject,
            r"\b(?:held|occurred|happened|conducted)\s+(?:in|on|at)\b|\btook\s+place\s+(?:in|on|at)\b",
            obj,
        )
        preposed = bool(re.search(
            rf"\b(?:on|in|at)\s+{_phrase_pattern(obj)}\s*,"
            rf"[^.;()]{{0,100}}{_phrase_pattern(subject)}"
            rf"[^.;()]{{0,60}}\b(?:was|were)\s+held\b",
            evidence,
            flags=re.IGNORECASE,
        ))
        if not (direct or preposed):
            return "event_date_argument_not_supported"
        return ""

    if relation == "used_in":
        if not _ordered_relation_frame(
            evidence,
            subject,
            r"\b(?:is|are|was|were)?\s*(?:used|applied|employed)\s+in\b",
            obj,
        ):
            return "used_in_argument_not_supported"
        return ""

    active_frames = {
        "features": r"\b(?:features?|featured|stars?|starred|starring)\b",
        "portrays": r"\b(?:portrays?|portrayed|portraying)\b",
        "stars_in": r"\b(?:stars?|starred|appears?|appeared|acts?|acted)\s+(?:as\s+[^.;()]{1,50}\s+)?in\b",
        "plays_for": r"\b(?:plays?|played|signed)\s+(?:professionally\s+)?for\b",
        "houses": r"\b(?:houses?|housed)\b",
        "located_in": r"\b(?:is|are|was|were)?\s*(?:located|situated)\s+(?:in|at|on)\b|\b(?:lies?|stood)\s+(?:in|at|on)\b",
        "headquartered_in": r"\b(?:is|are|was|were)?\s*(?:based|headquartered)\s+(?:in|at)\b",
        "has_capital": r"\b(?:['\u2019]s\s+)?capital\s+(?:at|in)\b",
        "event_location": r"\b(?:held|conducted)\s+(?:at|in)\b|\btook\s+place\s+(?:at|in)\b",
        "origin_location": r"\b(?:comes?|came|hails?|hailed)\s+from\b|\b(?:is|are|was|were)\s+(?:a\s+)?native\s+of\b|\boriginated?\s+in\b",
        "founded_in": r"\b(?:was|were)?\s*(?:founded|established|formed|opened)\s+in\b",
        "flows_into": r"\b(?:(?:flows?|drains?|empties)\s+into|joins?)\b",
        "composed_in_language": r"\bcomposed\b[^.;()]{0,100}\bin\b",
        "operates": r"\boperat(?:e|es|ed)\b",
        "owns": r"\bowns?\b|\bowned\b",
    }
    marker = active_frames.get(relation)
    if marker:
        if not _ordered_relation_frame(evidence, subject, marker, obj):
            return f"{relation}_argument_not_supported"
        return ""

    if relation == "has_occupation":
        subject_pattern = _phrase_pattern(subject)
        object_pattern = _phrase_pattern(obj)
        patterns = (
            rf"{subject_pattern}\s*,\s*(?:an?\s+|the\s+)?{object_pattern}(?:\s*[,.;)]|$)",
            rf"{subject_pattern}[^.;()]{{0,35}}\b(?:is|are|was|were|worked\s+as)\s+"
            rf"(?:an?\s+|the\s+)?{object_pattern}",
        )
        if not any(re.search(pattern, evidence, flags=re.IGNORECASE) for pattern in patterns):
            return "occupation_argument_not_supported"
        return ""

    if relation == "led_by":
        subject_pattern = _phrase_pattern(subject)
        object_pattern = _phrase_pattern(obj)
        role = r"(?:captain|chair|coach|director|head|leader|president)"
        if re.search(
            rf"\b{role}\s+of\s+(?:the\s+)?{subject_pattern}\s*,\s*{object_pattern}\b",
            evidence,
            flags=re.IGNORECASE,
        ):
            return ""
        return "leadership_argument_not_supported"

    passive_verbs = {
        "developed_by": r"developed",
        "directed_by": r"directed",
        "founded_by": r"founded|established",
        "produced_by": r"produced|manufactured",
        "recorded_by": r"recorded|performed",
        "operated_by": r"operated|managed|maintained|staffed",
        "owned_by": r"owned|acquired",
    }
    verbs = passive_verbs.get(relation)
    if verbs:
        passive = rf"\b(?:was|were|is|are)?\s*(?:{verbs})\s+by\b"
        if _ordered_relation_frame(evidence, subject, passive, obj):
            return ""
        active = rf"\b(?:{verbs.replace('written', 'wrote').replace('authored', 'authored')})\b"
        if _ordered_relation_frame(evidence, obj, active, subject):
            return ""
        return "agent_argument_not_supported"

    return ""


def relation_evidence_support(triple):
    """Return ``(supported, reason, score)`` for a predicate and its arguments."""
    from . import graph_builder as gb

    subject = normalize_space(triple.get("subject", ""))
    obj = normalize_space(triple.get("object", ""))
    evidence = normalize_space(triple.get("evidence", ""))
    predicate = gb.normalize_predicate(triple.get("predicate", ""), obj, evidence)
    relation = relation_key(predicate, obj, evidence)
    evidence_key = evidence.casefold()
    frame_reason = relation_frame_rejection_reason(predicate, subject, obj, evidence)

    if not subject or not obj or not evidence:
        return False, "missing_relation_argument_or_evidence", 0.0
    if frame_reason:
        return False, frame_reason, 0.0
    if is_deictic_nominal_mention(subject) or is_deictic_nominal_mention(obj):
        return False, "unresolved_deictic_argument", 0.0
    if gb.has_trailing_function_word(subject) or gb.has_trailing_function_word(obj):
        return False, "trailing_function_argument", 0.0
    if subject.casefold() not in evidence_key or obj.casefold() not in evidence_key:
        return False, "argument_not_verbatim_in_evidence", 0.0

    if relation in SPURIOUS_RELATIONS or relation == "know" or relation.startswith("know_"):
        return False, "incomplete_or_spurious_relation", 0.0

    type_reason = _relation_schema_type_rejection_reason(triple, relation)
    if type_reason:
        return False, type_reason, 0.0
    frame_reason = _relation_argument_frame_rejection_reason(
        relation,
        subject,
        obj,
        evidence,
    )
    if frame_reason:
        return False, frame_reason, 0.0

    if relation in {"designed_by", "created_by", "written_by"}:
        marker = {
            "designed_by": r"\bdesigned\s+by\s+([^.;,]+)",
            "created_by": (
                r"\b(?:created|designed|made|built)\b[^.;]{0,120}\bby\s+([^.;,]+)|"
                r"\b(?:EP|album|single)\s+by\s+the\s+(?:American\s+)?band\s+([^.;,]+?)(?=\s+that\b|[.;,]|$)"
            ),
            "written_by": r"\bwritten\s+by\s+([^.;,]+)",
        }[relation]
        matches = list(gb.re.finditer(marker, evidence, flags=gb.re.IGNORECASE))
        if not matches:
            return False, "relation_marker_missing", 0.0
        if _canonical(obj) in GENERIC_ROLE_ENDPOINTS:
            return False, "generic_relation_object", 0.0
        for match in matches:
            matched_text = match.group(0)
            if relation == "created_by" and gb.re.search(
                r"\band\s+[A-Za-z][A-Za-z-]{2,}\s+by\b",
                matched_text,
                flags=gb.re.IGNORECASE,
            ):
                continue
            agent = _clip_agent_phrase(next((group for group in match.groups() if group), ""))
            agent_candidates = [
                _clip_agent_phrase(value)
                for value in gb.re.split(r"\s+(?:and|or)\s+|,\s*", agent)
                if _clip_agent_phrase(value)
            ]
            prefix = evidence[:match.start()]
            if (
                any(
                    _endpoint_matches(obj, candidate, 0.75)
                    for candidate in [agent, *agent_candidates]
                )
                and subject.casefold() in prefix.casefold()
            ):
                return True, "", 1.0
        return False, "agent_argument_not_supported", 0.0

    if relation == "completed_in":
        match = gb.re.search(r"\bcompleted\s+in\s+((?:1[5-9]|20)\d{2})\b", evidence, flags=gb.re.IGNORECASE)
        if not match or _canonical(obj) != _canonical(match.group(1)):
            return False, "completion_value_not_supported", 0.0
        return True, "", 1.0

    if relation in {"alias_of", "known_as"}:
        parenthetical = gb.re.search(
            rf"{gb.re.escape(subject)}\s*\(\s*{gb.re.escape(obj)}\s*\)",
            evidence,
            flags=gb.re.IGNORECASE,
        )
        if parenthetical:
            return True, "", 1.0
        if _ordered_relation_frame(
            evidence,
            subject,
            r"\b(?:is|are|was|were)?\s*(?:also\s+)?(?:known|called|nicknamed)\s+as\b",
            obj,
        ):
            return True, "", 1.0
        match = gb.re.search(
            r"\b(?:known|called|nicknamed)\s+as\s+[\"']?([^\"'.;,]+)|"
            r"\b(?:called|nicknamed)\s+[\"']?([^\"'.;,]+)|"
            r"\breferred\s+to\s+as\s+[\"']?([^\"'.;,]+)",
            evidence,
            flags=gb.re.IGNORECASE,
        )
        alias = normalize_space(next((group for group in (match.groups() if match else []) if group), ""))
        alias = gb.re.split(
            r"\s+and\s+(?:is|are|was|were|has|have|had)\b",
            alias,
            maxsplit=1,
            flags=gb.re.IGNORECASE,
        )[0]
        if not alias or _canonical(obj) != _canonical(alias):
            return False, "alias_argument_not_supported", 0.0
        return True, "", 1.0

    if relation in {"adorn_with", "adorned_with"}:
        match = gb.re.search(
            r"^(.+?)\s+(?:is|are|was|were)\s+adorned\s+with\s+(.+)$",
            evidence,
            flags=gb.re.IGNORECASE,
        )
        if not match:
            return False, "adornment_marker_missing", 0.0
        expected_subject = normalize_space(match.group(1))
        expected_object = gb.re.split(
            r"\s+(?:designed|created|written)\s+by\b",
            normalize_space(match.group(2)),
            maxsplit=1,
            flags=gb.re.IGNORECASE,
        )[0]
        if not _endpoint_matches(subject, expected_subject, 0.65):
            return False, "adornment_subject_incomplete", 0.0
        if not _endpoint_matches(obj, expected_object, 0.75):
            return False, "adornment_object_incomplete", 0.0
        return True, "", 1.0

    if relation in RELATION_MARKERS and not predicate_supported_by_evidence(predicate, evidence, obj):
        return False, "relation_marker_missing", 0.0
    return True, "", 0.85 if relation in RELATION_MARKERS else 0.65


QUESTION_RELATION_PATTERNS = {
    "designed_by": r"\b(?:design|designed|designer|create|created|creator)\b",
    "created_by": r"\b(?:create|created|creator)\b",
    "written_by": r"\b(?:write|wrote|written|author)\b",
    "instance_of": r"\b(?:is|are|was|were|identified|described|recognized|recognised)\b",
    "alias_of": r"\b(?:known|called|name|named|nickname|title|referred\s+to\s+as)\b",
    "known_as": r"\b(?:known|called|name|named|nickname|title|referred\s+to\s+as)\b",
    "completed_in": r"\b(?:complete|completed|year|when)\b",
    "divided_between": r"\b(?:divide|divided|between)\b",
    "houses": r"\b(?:house|houses|housed|contain|contains)\b",
    "adorn_with": r"\b(?:adorn|adorned|decorate|decorated)\b",
    "near": r"\b(?:near|close|proximity)\b",
}


def question_relation_supported(question_data):
    """Reject questions that silently replace the source edge relation."""
    from . import graph_builder as gb

    question = normalize_space(question_data.get("question", ""))
    predicate = relation_key(question_data.get("predicate", ""))
    if not predicate:
        return True, ""
    if predicate == "know" or predicate.startswith("know_") or predicate in SPURIOUS_RELATIONS:
        return False, "question_uses_spurious_edge_relation"
    if gb.re.search(r"\bcommission(?:ed|ing)?\b", question, flags=gb.re.IGNORECASE) and predicate != "commissioned_by":
        return False, "question_relation_drift_commissioned"
    if gb.re.search(r"\b(?:associated|linked)\s+with\b", question, flags=gb.re.IGNORECASE) and predicate not in {"associated_with", "related_to"}:
        return False, "question_relation_drift_generic_association"
    pattern = QUESTION_RELATION_PATTERNS.get(predicate)
    if pattern and not gb.re.search(pattern, question, flags=gb.re.IGNORECASE):
        return False, "question_does_not_express_edge_relation"
    return True, ""
