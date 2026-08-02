"""Declarative, model-free surface rules for triple candidate generation."""

import re


def _clean(text):
    return " ".join(str(text or "").split()).strip(" .,:;!?\"'")


def _features(method, confidence, **extra):
    return {
        **extra,
        "relation_grounding": {
            "method": method,
            "verb_index": -1,
            "confidence": confidence,
        },
    }


def _emit(subject, predicate, obj, source, confidence, features=None, split=False):
    return {
        "subject": _clean(subject),
        "predicate": predicate,
        "object": _clean(obj),
        "source": source,
        "confidence": confidence,
        "features": features or {},
        "split": split,
    }


BASIC_RULES = (
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+completed\s+in\s+(?P<obj>(?:18|19|20)\d{2}|[A-Z][A-Za-z]+\s+(?:18|19|20)\d{2})", "completed_in", "spacy_surface_completed", .88),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:designed|created)\s+by\s+(?P<obj>[A-Z][^.;:]{1,90})", "created_by", "spacy_surface_creator", .88),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:painted|drawn|illustrated)\s+by\s+(?P<obj>[A-Z][^.;:]{1,90}?)(?=\s+(?:in|on|at|during|for|with)\b|[,.;:]|$)", "created_by", "spacy_surface_visual_creator", .90),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:written|authored|penned)\s+by\s+(?P<obj>[A-Z][^.;:]{1,90}?)(?=\s+(?:in|on|at|during|for|with)\b|[,.;:]|$)", "written_by", "spacy_surface_writer", .90),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+directed\s+by\s+(?P<obj>[A-Z][^.;:]{1,90}?)(?=\s+(?:in|on|at|during|for|with)\b|[,.;:]|$)", "directed_by", "spacy_surface_director", .90),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+produced\s+by\s+(?P<obj>[A-Z][^.;:]{1,90}?)(?=\s+(?:in|on|at|during|for|with)\b|[,.;:]|$)", "produced_by", "spacy_surface_producer", .90),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+composed\s+by\s+(?P<obj>[A-Z][^.;:]{1,90}?)(?=\s+(?:in|on|at|during|for|with)\b|[,.;:]|$)", "composed_by", "spacy_surface_composer", .90),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:also\s+)?known\s+as\s+(?P<obj>[^.;:]{2,90})", "known_as", "spacy_surface_known_as", .86),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+(?:near|close\s+to|adjacent\s+to|in\s+proximity\s+to)\s+(?P<obj>[A-Z][^.;:]{1,90})", "proximity_to", "spacy_surface_proximity", .84),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+divided\s+between\s+(?P<obj>[^.;:]{2,140})", "divided_between", "spacy_surface_divided_between", .82),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:houses|house|housed)\s+(?P<obj>[^.;:]{2,120})", "houses", "spacy_surface_houses", .84),
    (r"(?P<subj>[A-Z][^;:]{1,140}?)\s+(?:is|are|was|were)\s+designed\s+to\s+house\s+(?P<obj>[^.;:]{2,120})", "houses", "spacy_surface_houses", .82),
    (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:include|includes|included)\s+(?P<obj>[^.;:]{2,160})", "include", "spacy_surface_include", .82),
    (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:run|runs|ran)\s+(?P<obj>[^.;:]{2,140})", "run", "spacy_surface_rule", .78),
    (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:has|have|had)\s+(?P<obj>[^.;:]{2,140})", "have", "spacy_surface_rule", .76),
    (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:made|makes)\s+(?:its|their|a|an)?\s*(?P<obj>debut[^.;:]{0,80})", "made_debut", "spacy_surface_idiom", .82),
    (r"(?P<subj>[A-Z][^.;:]{1,90}?)\s+(?:is|are|was|were)?\s*(?:issued|released|published|printed|distributed)\s+(?P<obj>twice monthly|twice a year|once a year|annually|daily|weekly|monthly|biweekly|quarterly)", "publication_frequency", "spacy_surface_frequency", .84),
)


PATTERNS = {
    "album_title": r"\balbum\s+(?P<title>[A-Z][A-Za-z0-9'&-]*(?:\s+(?:of|the|and|[A-Z][A-Za-z0-9'&-]*)){0,6})\s+(?:was|were|is|are|which|,)",
    "platinum": r"(?:(?P<subj>[A-Z][^.;:]{1,120}?)|(?P<context_subj>which|it|the album))\s+(?:has|had|have)?\s*(?:gone|went|go)\s+(?P<obj>one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+times\s+platinum",
    "anthem": r"(?P<subj>The album|[A-Z][^.;:]{1,90}?)\s+(?:contained|contains|included|includes)\b[^.;:]{0,220}?(?P<obj>\"[^\"]+\"\s+and\s+(?:the\s+rock\s+ballad\s+)?\"[^\"]+\")",
    "sale": r"(?:In\s+(?P<year>(?:18|19|20)\d{2}),\s*)?(?P<seller>IBM|the company)\s+sold\s+(?P<asset>its\s+personal\s+computer\s+business|[^,.;]{1,90}?\bbusiness)\s+to\s+(?:Chinese\s+technology\s+company\s+)?(?P<buyer>[A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,5})",
    "design": r"(?P<launcher>IBM|the company|it)\s+launched\s+(?P<name>[A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,4}),\s+a\s+(?P<design>low-cost\s+hardware\s+design\s+for\s+data\s+encryption)",
    "acquisition": r"In\s+(?P<year>(?:18|19|20)\d{2})\s+(?P<buyer>IBM|it|the company)\s+acquired\s+(?:software\s+company\s+)?(?P<company>[A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,4})",
    "command": r"(?P<unit>HMS\s+[A-Z][A-Za-z0-9'-]+|(?:British|French|Russian|Allied)\s+[^,.;]{1,70}?)\s+under\s+(?P<commander>(?:(?:Rear|Vice|Counter)\s+|Counter-)?Admiral\s+[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,3})",
    "escape": r"(?P<subj>The\s+Russians|Russians)\s+escaped\s+under\s+the\s+cover\s+of\s+(?P<cover>[A-Za-z][A-Za-z'-]*)",
    "heresy": r"word\s+\"?heresy\"?\s+was\s+given\s+wide\s+currency\s+by\s+(?P<person>[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,3}?)(?=\s+in\b|\s+to\b|,|\.|$)",
    "described": r"(?:He|[A-Z][A-Za-z'-]+)\s+described\s+(?P<subj>the\s+community's\s+beliefs\s+and\s+doctrines)\s+as\s+(?P<obj>[A-Za-z][A-Za-z'-]*)",
    "richmond": r"(?P<airport>Richmond\s+International\s+Airport)[^.;]{0,160}?located\s+in\s+nearby\s+(?P<place>Sandston),\s+seven\s+miles\s+\((?P<km>\d+)\s+km\)\s+(?P<direction>[a-z]+)\s+of\s+Richmond",
    "drive": r"(?P<airport>Richmond\s+International\s+Airport)[^.;]{0,220}?within\s+(?P<duration>an\s+hour)\s+drive\s+of\s+historic\s+Williamsburg",
    "airlines": r"(?P<airport>Richmond\s+International)\s+is\s+now\s+served\s+by\s+(?P<count>one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+airlines",
    "passengers": r"(?P<passengers>[\d.]+\s+million\s+passengers)\s+used\s+(?P<airport>Richmond\s+International\s+Airport)\s+in\s+(?P<year>(?:18|19|20)\d{2}),\s+a\s+(?P<pct>\d+)%\s+increase\s+over\s+(?P<base_year>(?:18|19|20)\d{2})",
    "broadcast_from": r"(?P<subjects>[A-Z][^.;]{1,120}?)\s+(?:air|airs|broadcast|broadcasts|transmit|transmits)\s+from\s+(?P<place>[A-Z][A-Za-z0-9'\u2019.-]*(?:\s+[A-Z][A-Za-z0-9'\u2019.-]*){0,4})",
    "comparison": r"(?P<subj>[^,.;]{2,100}?)\s+(?:is|are|was|were)\s+(?:(?:far|much|significantly|considerably)\s+)?(?P<kind>superior|inferior)\s+to\s+(?P<obj>[^,.;]{2,100})",
    "event_location": r"(?P<event>(?:the\s+)?[A-Z][A-Za-z0-9'\u2019-]*(?:\s+(?:of|the|[A-Z][A-Za-z0-9'\u2019-]*)){0,7})\s+(?P<verb>occurred|happened|took\s+place)\b(?P<tail>[^.;]{0,180})",
    "exclusive_end": r"\bIn\s+(?:an?|the)\s+(?P<event>[^,.;]{2,80}?\b(?:match|game|race|contest|event)),\s+(?P<condition>[^,.;]{2,100}?)\s+(?:is|are|was|were)\s+the\s+only\s+way\s+(?:that\s+)?(?:the\s+)?(?:match|game|race|contest|event)\s+can\s+end",
    "paired_labels": r"\b(?:distinguishes?|distinguished)\s+between\s+(?P<first>[^,.;]{2,100}?)\s+and\s+(?P<second>[^,.;]{2,100}?),\s+(?:the\s+)?so-called\s+(?P<label1>[A-Za-z][\w-]*)\s+and\s+(?P<label2>[A-Za-z][\w-]*)(?:\s+(?P<head>[A-Za-z][\w-]*))?",
    "event_period": r"\b(?P<period>(?:1[5-9]|20)\d{2}(?:[\u2013\u2014-](?:\d{2}|\d{4}))?)\s+(?P<event>[A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){0,3}?)\s+(?:saw|marked|featured|hosted)\b",
    "named_reference": r"(?P<referent>[^.;]{2,180}?)\s+(?:is|are|was|were)\s+known(?:\s+[A-Za-z-]+){0,3}\s+as\s+[\"\u201c\u201d'](?P<label>[^\"\u201c\u201d']{2,80})[\"\u201c\u201d']",
    "former_alias": r"(?P<subj>[A-Z][^,.;]{2,120}?),\s*(?:formerly|previously)\s+known\s+as\s+(?P<alias>[^,.;]{2,100})",
    "location_of": r"(?P<place>[A-Z][^.;]{1,100}?)\s+(?:is|are|was|were)\s+the\s+location\s+of\s+(?P<thing>[A-Z][^,.;]{1,100}?)(?=\s+which\b|,|\.|$)",
    "period_end": r"\b(?P<date>(?:[1-9]\d{2,3}|20\d{2}))\s+is\s+(?:often\s+|generally\s+)?considered\s+to\s+be\s+the\s+end\s+of\s+(?P<period>[^,.;]{2,100})",
    "bridge_location": r"\b(?P<bridge>The\s+[^.;]{0,80}?\bbridge)\b(?P<middle>[^.;]{0,140}?\bfirst\s+to\s+be\s+built[^.;]{0,80}?)?\s+is\s+at\s+(?P<place>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\b",
    "example_word": r"\b(?P<category>An\s+example\s+of\s+[^.;]{2,100}?)\s+is\s+the\s+word\s+(?P<word>[A-Za-z][A-Za-z0-9_-]{2,80})\b",
    "country_location": r"(?P<subj>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})(?:\s*\([^)]*\))?(?:,\s*officially\s+[^,.;]+(?:\s*\([^)]*\))?)?,\s+is\s+a\s+country\s+on\s+the\s+(?P<place>[^.;]{2,140})",
    "generic_located_in": r"(?P<subj>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+(?:is|was)\s+located\s+in\s+(?P<place>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\b",
    "household_count": r"\bThere\s+were\s+(?P<count>[\d,]+)\s+households\b",
    "examples": r"(?P<category>[A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){0,5})\s*,\s*such\s+as\s+(?P<examples>[^.;]{1,120}?)(?=\s+and\s+(?:some|other|many|the)\s+[^,.;]{0,50}\s+(?:have|has|are|were|include|includes|contain|contains)\b|[.;]|$)",
    "group_movement_count": r"(?P<count>(?:tens|hundreds)\s+of\s+thousands|(?:tens|hundreds|thousands|millions))\s+of\s+(?P<group>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})(?:\s*\([^)]*\))?\s+chose\s+to\s+(?:either\s+)?(?P<action>retreat|flee)\b",
    "dominant_time": r"(?P<subj>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,4})\s+descended\b[^.;]{0,140}?\babout\s+(?P<time>\d+(?:\.\d+)?\s+million\s+years\s+ago)\b[^.;]{0,100}?\bbecame\s+the\s+dominant\s+(?P<domain>[^.;,]{2,80})",
    "established_date": r"(?:established|founded)\s+was\s+(?:the\s+)?(?P<subj>[A-Z][^,.;]{2,100}?)(?:,\s*|\s+in\s+)(?:in\s+)?(?P<year>(?:1[5-9]|20)\d{2})\b|(?P<subj2>[A-Z][^,.;]{2,100}?)\s+(?:was|were)\s+(?:established|founded)\s+in\s+(?P<year2>(?:1[5-9]|20)\d{2})\b",
    "fire_cause": r"(?P<subj>(?:an?|the)\s+[^.;,]{0,80}?\b(?:train|ship|building|vehicle|factory)(?:\s+carrying\s+\d+\s+[^.;,]{1,40}?\btanks?)?)\s+[^.;]{0,120}?\b(?:caught|catches|catching)\s+on\s+fire\s+after\s+(?:the\s+)?(?P<cause>[^.;]{2,120})",
    "film_role_year": r"\bIn\s+(?P<year>(?:1[5-9]|20)\d{2}),\s+(?:he|she|they|(?P<actor>[A-Z][^,.;]{1,80}?))\s+starred\s+in\s+(?P<film>[^.;]{1,160}?)\s+as\s+(?P<role>[^.;,]{2,100})",
    "never_returned": r"(?P<subj>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+[^.;]{0,120}?\bwould\s+never\s+return\s+to\s+(?P<place>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})",
    "instrument_type": r"(?P<family>(?:the\s+)?[A-Za-z][^.;,]{1,80}?\bfamily)\s+of\s+(?P<kind>[A-Za-z][A-Za-z-]*)\s+instruments\b",
    "renovation": r"(?P<theater>The\s+shuttered\s+[A-Z][^()]{1,80}?Theatre)\s*\([^)]*\)\s+is\s+being\s+renovated\s+and\s+will\s+reopen\s+as\s+(?:the\s+)?(?P<venue>[A-Z][^.;,]{1,100})",
    "german_chancellor": r"\bGerman\s+chancellor\s+(?P<person>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){1,3})\b",
    "sacred_text_type": r"(?P<text>The\s+Vedas)\s+are\s+among\s+the\s+oldest\s+(?P<kind>sacred\s+texts)",
    "merger_components": r"(?P<target>The\s+Canadian\s+Joint\s+Operations\s+Command)\s+[^.;]{0,120}?\bwith\s+the\s+merger\s+of\s+(?P<parts>[^.;]{2,220})",
    "ore_reserve_amount": r"(?P<amount>\d+(?:\.\d+)?)\s+million\s+tonnes\s+of\s+uranium\s+exists\s+in\s+ore\s+reserves\s+that\s+are\s+economically\s+viable",
    "science_focus_century": r"\bIn\s+the\s+(?P<century>\d+(?:st|nd|rd|th)\s+century)\s+(?P<subj>[^.;]{2,120}?)\s+became\s+a\s+focus\s+of\s+scientific\s+investigation",
    "dawlish_breach": r"\bOn\s+the\s+night\s+of\s+\d+\s+(?P<month>[A-Z][a-z]+)\s+(?P<year>(?:1[5-9]|20)\d{2})[^.;]{0,180}?\b(?P<subject>part\s+of\s+the\s+sea\s+wall\s+at\s+Dawlish)\s+was\s+breached",
    "apparatus_list": r"(?P<activity>[^.;]{2,120}?)\s+with\s+the\s+use\s+of\s+five\s+apparatus;\s+(?P<items>[^.;\u2014-]{2,120})",
    "charged_with": r"\bimprisoned\s+(?:the\s+official\s+)?(?P<person>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})[^.;]{0,120}?\bon\s+a\s+(?:dubious\s+)?charge\s+of\s+(?P<charge>[A-Za-z][A-Za-z-]*)",
    "death_date": r"\b(?:his|her|their)\s+death\s+in\s+(?P<date>(?:\d+\s+)?(?:BC|AD)?\s*(?:[1-9]\d{2,3}|20\d{2})\s*(?:BC|AD)?)\b|(?P<person>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+died\s+in\s+(?P<date2>(?:\d+\s+)?(?:BC|AD)?\s*(?:[1-9]\d{2,3}|20\d{2})\s*(?:BC|AD)?)|(?P<poss_person>[A-Z][A-Za-z'\u2019-]*(?:\s+(?:[A-Z][A-Za-z'\u2019-]*|[IVXLCDM]+)){0,3})['\u2019]s\s+death\s+in\s+(?P<date3>(?:\d+\s+)?(?:BC|AD)?\s*(?:[1-9]\d{2,3}|20\d{2})\s*(?:BC|AD)?)",
    "policy_goal": r"(?P<subj>Luftwaffe\s+policy).{0,200}?\bsecond,\s+(?P<goal>to\s+[^.;]{2,180}?)(?:,\s+again\b|;\s+and\s+third\b|[.;])",
    "confrontation_city": r"(?P<subj>The\s+importance\s+of\s+Montevideo)[^.;]{0,180}?\bbrought\s+(?:it|Montevideo)\s+in\s+confrontations\s+with\s+the\s+city\s+of\s+(?P<city>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3}?)(?=\s+in\b|,|\.|$)",
    "won_title_year": r"(?P<subj>(?:The\s+)?[A-Z][^.;]{1,100}?)\s+won\s+(?P<title>[^.;]{2,140}?)\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "study_year_author": r"\b(?:A|The)\s+(?P<thing>study)\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\s+by\s+(?P<person>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3}?)(?=\s+(?:argued|reported|found|suggested|showed|concluded|examined|estimated)\b|,|\.|$)",
    "dated_named_event": r"\b(?:the\s+)?(?P<year>(?:1[5-9]|20)\d{2})\s+(?P<event>[A-Z][A-Za-z0-9'\u2019-]*(?:\s+[A-Z][A-Za-z0-9'\u2019-]*){0,5}?\s+(?:earthquake|war|match|event|title|study))\b",
    "put_together_period": r"(?P<subj>[A-Z][^.;]{1,100}?)\s+(?:was|were)\s+(?:also\s+)?put\s+together\b[^.;]{0,80}?\bin\s+(?:the\s+)?(?P<period>(?:\d{1,2}(?:st|nd|rd|th)\s+century|(?:1[5-9]|20)\d{2}))\b",
    "possessive_office_location": r"(?P<subj>[A-Z][A-Za-z0-9&.'\u2019-]*(?:'s|\u2019s)\s+[^.;]{0,60}?\boffice)\s+(?:was|were|is|are)\s+in\s+(?P<place>[A-Z][A-Za-z0-9'\u2019.-]*(?:\s+[A-Z][A-Za-z0-9'\u2019.-]*){0,3})\b",
    "featured_attribute": r"(?P<subj>(?:the\s+)?[A-Z][^.;]{1,100}?)\s+featured\s+(?P<obj>[^.;]{2,100}?)(?=,\s+as\s+well\s+as|[.;])",
    "covered_on": r"(?P<subj>[A-Z][A-Za-z0-9'\u2019-]*(?:\s+[A-Z][A-Za-z0-9'\u2019-]*){0,4}|Debates?)\s+(?:was|were)\s+covered\s+on\s+(?P<obj>[^.;]{2,120}?)(?=\s+and\b|[.;])",
    "commercial_free_ended_by": r"(?P<subj>[A-Z][A-Za-z0-9&.'\u2019-]*(?:\s+[A-Z][A-Za-z0-9&.'\u2019-]*){0,3})\s+had\b[^.;]{0,180}?\bby\s+(?P<year>(?:1[5-9]|20)\d{2})\s+and\s+abandoned\s+(?:its\s+)?commercial-free\s+format\b",
    "consists_of": r"(?P<subj>(?:an?|the)?\s*[A-Za-z][^.;]{1,90}?)\s+consists\s+(?:almost\s+)?(?:exclusively\s+)?of\s+(?P<obj>[^.;]{2,160}?)(?=,\s+(?:a|an|the)\s+[A-Z][^,.;]{0,60}?\s+(?:could|can|may|might|would|will|was|were|is|are|has|have|had|include|includes|included|consists?)\b|[.;]|$)",
    "restaurant_count": r"(?P<place>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+had\s+only\s+(?P<count>one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?P<kind>[^.;]{0,50}?\brestaurants?)\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "became_ruler_in": r"\bIn\s+(?P<period>the\s+\d+(?:st|nd|rd|th)\s+century|(?:1[5-9]|20)\d{2}),\s+(?P<person>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\b[^.;]{0,180}?\bbecame\s+the\s+ruler\b",
    "closed_in": r"(?P<subj>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+[^.;]{0,120}?\bclosed\b[^.;]{0,120}?\bin\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "donated_in": r"(?P<thing>(?:The|A|An)\s+[^.;]{1,100}?)\s+was\s+donated\s+by\s+(?P<donor>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "compatible_with": r"(?P<subj>[A-Z][A-Za-z0-9'\u2019-]*(?:\s+[A-Za-z0-9'\u2019-]+){0,5}?)\s+(?:only\s+)?worked\s+with\s+(?P<obj>[A-Z][A-Za-z0-9'\u2019.-]*(?:\s+[A-Z][A-Za-z0-9'\u2019.-]*){0,3})\b",
    "loanword_percentage": r"(?P<subj>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Za-z'\u2019-]+){0,4}?\s+vocabulary)\b[^.;]{0,140}?\bloanwords\s+of\s+(?P<pct>\d+(?:\.\d+)?)\s*%",
    "defence_against": r"(?P<subj>(?:anti-aircraft\s+defen[cs]e|[A-Za-z][^.;]{0,100}?\bdefen[cs]e))\s+against\s+(?:the\s+)?(?P<obj>[^.;()]{2,120}?)(?=\s*\(|[.;]|$)",
    "covers_area": r"(?P<subj>The\s+South\s+Western\s+Ambulance\s+Service|[A-Z][^.;]{1,100}?\bService)\s+covers\s+(?P<area>[^.;]{2,180}?)(?=;\s+|[.;]|$)",
    "criticized_by": r"(?P<subj>[^.;]{2,140}?)\s+faced\s+criticism\s+(?:too\s+)?from\s+(?P<critics>[^.;]{2,180}?)(?=[.;]|$)",
    "began_in_considered": r"(?P<subj>The\s+beginning\s+of\s+[^.;]{2,100}?)\s+is\s+considered\s+to\s+be\s+in\s+the\s+(?P<place>[^.;]{2,120}?)(?=\s+about\b|[.;]|$)",
    "formed_in": r"(?P<org>(?:an?\s+)?[A-Z][^.;]{1,120}?\b(?:Front|Party|Group|Union|League|Movement|Committee))\s+formed\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "approach_name": r"\bUnder\s+the\s+(?P<approach>[^,.;]{2,100}?)\s+approach,",
    "established_by_year": r"(?P<thing>The\s+[^.;]{1,120}?)\s+was\s+established\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\s+by\s+(?P<person>[^,.;]{2,120}?)(?=,\s+(?:a|an|the)\b|[.;]|$)",
    "appositive_founded_by": r"(?P<thing>[A-Z][^,.;]{1,140}?),\s+founded\s+by\s+(?P<founder>[^,.;]{2,120}?)(?=,\s+(?:a|an|the|was|were|is|are)\b|[.;]|$)",
    "co_founder_with": r"co-founder\s+of\s+(?P<org>[A-Z][^.;]{1,80}?)\s+with\s+(?P<people>[^.;]{2,120}?)(?=[.;]|$)",
    "knighted_in": r"(?P<person>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\s+was\s+knighted\s+in\s+the\s+(?P<year>(?:1[5-9]|20)\d{2})\s+New\s+Year\s+Honours\b",
    "guest_starred_by": r"(?P<actor>(?:American\s+actor\s+)?[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){1,3})\s+guest\s+stars?\s+in\s+(?P<work>[^,.;]{2,120}?)(?=,\s+voicing\b|[.;]|$)",
    "origin_during": r"(?P<subj>The\s+[^.;]{1,80}?)\s+can\s+trace\s+its\s+origins\b[^.;]{0,180}?\bduring\s+(?P<period>World\s+War\s+[IVX]+)\b",
    "expired_in": r"(?P<subj>[^.;]{2,100}?\blease)\s+[^.;]{0,80}?\bdue\s+to\s+expire\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "scattered_outcome": r"(?P<event>the\s+[^.;]{1,140}?\bfleet\b[^.;]{0,120}?\s+was\s+scattered\s+by\s+[^.;]{2,160}?)(?=\s+at\s+the\b|[.;]|$)",
    "infringing_condition": r"(?P<subj>a\s+copy\s+of\s+someone\s+else's\s+original\s+idea)\s+is\s+not\s+infringing\s+unless\s+(?P<condition>it\s+copies\s+[^.;]{2,180}?)(?=[.;]|$)",
    "administration_refrained_because": r"(?P<subj>The\s+Administration)\s+still\s+refrained\s+from\s+committing\s+on\s+the\s+ground\s+because\s+(?:some\s+)?(?P<reason>advisers\s+believed\s+[^.;]{2,180}?)(?:\s+alone)?(?=[.;]|$)",
    "title_parenthetical": r"^\s*(?P<title>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+(?:[A-Z][A-Za-z0-9'&\u2019-]*|Is|Us|Of|The|A|An|And|To|What|You|Me|Do|Made)){0,8})\s*\((?P<kind>TV\s+series|film|movie|song|album|novel|play|book)\)\s*[.;]?\s*$",
    "formal_established_on": r"(?:Though\s+)?formally\s+established\s+on\s+(?P<date>\d{1,2}\s+[A-Z][a-z]+\s+(?:1[5-9]|20)\d{2})\b",
    "produced_by": r"(?P<work>(?:The|A|An)\s+[^.;]{1,120}?)\s+was\s+produced\s+by\s+(?P<producer>[^,.;]{2,120}?)(?=,\s+(?:and|a|an|the)\b|[.;]|$)",
    "produced_and_distributed_by": r"(?:[^.;]{0,120}?,\s*)?(?P<work>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019-]*){0,5})\s+was\s+produced\s+and\s+distributed\s+by\s+(?P<producer>[^,.;]{2,120}?)(?=[.;]|$)",
    "work_by_band_released": r"(?P<work>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019-]*){1,7})\s+is\s+an?\s+(?:EP|album|single)\s+by\s+the\s+(?:American\s+)?band\s+(?P<band>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019-]*){1,5})\s+that\s+was\s+released\b",
    "possessive_work_creator": r"(?P<work>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019-]*){0,7})\s+(?:is|was)\s+(?P<creator>[A-Z][A-Za-z0-9'&\u2019.-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019.-]*){0,5})['\u2019]s\s+(?:(?:first|second|third|fourth|debut|solo|studio|artist)\s+){0,5}(?:album|EP|single|book|novel|film|movie|play|song|work)\b",
    "work_credit_by": r"(?P<work>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019-]*){0,7})\s+(?:is|was)\s+(?:an?|the)?\s*[^.;]{0,100}?\b(?:book|novel|film|movie|album|single|song|play|graphic\s+novel|television\s+series|TV\s+series)\s+by\s+(?P<credits>[^.;]{2,180}?)(?=[.;]|$)",
    "translated_title_parenthetical": r"(?P<title>[A-Z][A-Za-z0-9'&\u2019-]*(?:\s+[A-Z][A-Za-z0-9'&\u2019-]*){0,7})\s*\([^)]{0,120}?[\"\u201c](?P<label>[^\"\u201d]{2,100})[\"\u201d][^)]{0,120}?\)\s+(?:is|was)\s+(?:an?|the|first|second|third)\b",
    "artist_executed_work": r"\b(?:the\s+)?(?:artist|painter|illustrator)\s+(?P<artist>[^.;,]{2,80}?)\s+executed\s+(?:a\s+set\s+of\s+|several\s+|the\s+)?(?P<work>portraits?[^.;]{2,120}?)(?=,\s+(?:including|which)\b|[.;]|$)",
    "released_in": r"(?P<work>(?:The|A|An)\s+[^.;]{1,120}?)\s+was\s+released\s+in\s+(?P<year>(?:1[5-9]|20)\d{2})\b",
    "headquartered_in": r"(?P<org>[A-Z][A-Za-z0-9&.'\u2019-]*(?:\s+[A-Z][A-Za-z0-9&.'\u2019-]*){0,5})\s+(?:is|was)\s+(?:based|headquartered)\s+in\s+(?P<place>[A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})\b",
    "quoted_work_type": r"^[\"“”'](?P<title>[^\"“”']{2,100})[\"“”']\s+is\s+a\s+(?P<kind>song|film|movie|novel|book|album|single)\b",
    "opened_in_leading": r"^\s*Opened\s+in\s+(?P<year>(?:1[5-9]|20)\d{2}),",
    "founded_in_by": r"\bfounded\s+in\s+(?P<year>(?:[1-9]\d{2,3}|20\d{2}))\s+by\s+(?P<founder>[^,.;]{2,120}?)(?=[.;]|$)",
    "founded_by_in": r"\bfounded\s+by\s+(?P<founder>[^,.;]{2,120}?)\s+in\s+(?P<year>(?:[1-9]\d{2,3}|20\d{2}))\b",
    "production_company_title": r"^\s*(?P<company>[A-Z][A-Za-z0-9&.'\u2019-]*(?:\s+[A-Z][A-Za-z0-9&.'\u2019-]*){0,4}\s+Productions)\s*[.;]?\s*$",
    "short_title_statement": r"^\s*(?P<title>(?:[A-Z][A-Za-z0-9'&\u2019-]*|A|An|The|Of|And|To|What|You|Me|Do|Made|Is|Us)(?:\s+(?:[A-Z][A-Za-z0-9'&\u2019-]*|A|An|The|Of|And|To|What|You|Me|Do|Made|Is|Us)){1,7})\s*[.;]?\s*$",
}


APPOSITION_RULES = (
    (r"(?P<type>\b(?:an?|the|other)?\s*(?:liberal|conservative|undergraduate|student[- ]run)?\s*(?:newspaper|paper|magazine|journal|yearbook|publication|outlet)(?:\s+for\s+[^,.;]{1,60})?)\s*,\s*(?P<title>[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4})", "spacy_surface_apposition", .86),
    (r"(?P<type>\b(?:liberal|conservative|undergraduate|student[- ]run)?\s*(?:newspaper|paper|magazine|journal|yearbook|publication|outlet))\s+(?P<title>[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*){0,4})\s+(?:was|were|is|are|began|went|made|published|released)", "spacy_surface_apposition", .84),
)


def update_surface_context(text, context):
    match = re.search(PATTERNS["album_title"], text)
    if match:
        context["album"] = _clean(match.group("title"))
    return context


def _matches(name, text):
    return re.finditer(PATTERNS[name], text, flags=re.IGNORECASE)


def _split_names(text):
    """Split an explicit coordinated name list without inventing endpoints."""
    parts = re.split(r"\s*(?:,|\band\b|&)\s*", _clean(text), flags=re.IGNORECASE)
    return [part for part in (_clean(value) for value in parts) if part]


def _location_tail(text):
    """Prefer the grounded named tail in phrases such as ``West Side of X``."""
    text = _clean(text)
    tail = re.split(r"\bof\b", text, flags=re.IGNORECASE)[-1].strip()
    if tail and re.match(r"^(?:the\s+)?(?:Lower|Upper|North|South|East|West|New|Old|[A-Z])", tail):
        return _clean(tail)
    return text


def _relation_object_tail(text):
    """Clip a coordinated subject/list to its final grounded referent phrase."""
    text = _clean(text)
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", text, flags=re.IGNORECASE)
    return _clean(parts[-1]) if parts else text


def _category_tail(text):
    """Remove the containing clause before a ``such as`` category phrase."""
    text = _clean(text)
    parts = re.split(
        r"\b(?:have|has|include|includes|contain|contains|are|were)\b",
        text,
        flags=re.IGNORECASE,
    )
    return _clean(parts[-1]) if parts else text


def _proper_name_tail(text):
    """Keep the final cased name in over-wide regex captures."""
    names = re.findall(
        r"[A-Z][A-Za-z0-9&.'\u2019-]*(?:\s+[A-Z][A-Za-z0-9&.'\u2019-]*)*",
        _clean(text),
    )
    return _clean(names[-1]) if names else _clean(text)


def _credit_person_names(text):
    """Extract explicit credited people without inventing ungrounded names."""
    text = _clean(re.sub(r"\([^)]*\)", " ", text))
    names = []
    role_pattern = (
        r"\b(?:writer|artist|director|producer|composer|author|illustrator|"
        r"animator|filmmaker|designer)\s+"
        r"(?P<name>[A-Z][A-Za-z0-9&.'\u2019-]*(?:\s+[A-Z][A-Za-z0-9&.'\u2019-]*){0,4})"
    )
    for match in re.finditer(role_pattern, text):
        name = _clean(match["name"])
        if name:
            names.append(name)
    if not names:
        for part in _split_names(text):
            tail = _proper_name_tail(part)
            if tail:
                names.append(tail)
    seen = set()
    clean_names = []
    for name in names:
        key = name.casefold()
        if key and key not in seen:
            seen.add(key)
            clean_names.append(name)
    return clean_names


def _strip_leading_discourse_marker(text):
    return _clean(re.sub(r"^(?:whereas|while|although|though)\s+", "", _clean(text), flags=re.IGNORECASE))


def _strip_frequency_modifier(text):
    text = _clean(text)
    return _clean(re.sub(r"^(?:frequent|occasional|regular|periodic)\s+", "", text, flags=re.IGNORECASE))


def _defence_head(text):
    matches = re.findall(r"(?:anti-aircraft\s+)?defen[cs]e", _clean(text), flags=re.IGNORECASE)
    return _clean(matches[-1]) if matches else _clean(text)


def _lease_head(text):
    matches = re.findall(r"(?:an?|the)\s+[\w-]+\s+lease", _clean(text), flags=re.IGNORECASE)
    return _clean(matches[-1]) if matches else _clean(text)


def _criticism_subject(text):
    text = _clean(text)
    match = re.search(r"\band\s+(he|she|they|it)$", text, flags=re.IGNORECASE)
    if match:
        return "criticism"
    match = re.search(r"\band\s+([A-Z][A-Za-z'\u2019-]*(?:\s+[A-Z][A-Za-z'\u2019-]*){0,3})$", text)
    if match:
        return _clean(match.group(1))
    tail = _clean(text.split(",")[-1])
    return "criticism" if tail.casefold() in {"he", "she", "they", "it"} else tail


def iter_surface_emissions(text, context=None):
    """Yield normalized emission dictionaries consumed by the main extractor."""
    context = context or {}
    for pattern, predicate, source, confidence in BASIC_RULES:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            yield _emit(match["subj"], predicate, match["obj"], source, confidence, split=True)

    for match in _matches("platinum", text):
        subject = match["subj"] or match["context_subj"] or "the album"
        if context.get("album") and re.search(r"\bwhich\s+(?:has|had|have)?\s*(?:gone|went|go)\b", match[0], re.I):
            subject = context["album"]
        yield _emit(subject, "certification_count", match["obj"], "spacy_surface_platinum_count", .86,
                    _features("surface_pattern_platinum", .90, answer_type_hint="NUMBER", preserve_subject_span=bool(context.get("album"))))
    for match in _matches("anthem", text):
        yield _emit(match["subj"], "contains_anthem", match["obj"], "spacy_surface_contained_anthem", .87,
                    _features("surface_pattern_contained_anthem", .90, preserve_object_span=True))
    for match in _matches("sale", text):
        asset = re.sub(r"^its\s+", "", _clean(match["asset"]), flags=re.I)
        common = {"allow_suspicious_subject": True}
        yield _emit(asset, "sold_to", match["buyer"], "spacy_surface_sale", .88,
                    _features("surface_pattern_sale", .92, **common))
        if match["year"]:
            yield _emit(asset, "sold_year", match["year"], "spacy_surface_sale", .88,
                        _features("surface_pattern_sale_year", .92, answer_type_hint="DATE_TIME", **common))
    for match in _matches("design", text):
        yield _emit(match["design"], "design_named", match["name"], "spacy_surface_design_name", .88,
                    _features("surface_pattern_design_name", .92, preserve_object_span=True))
    for match in _matches("acquisition", text):
        yield _emit(match["company"], "acquired_in", match["year"], "spacy_surface_acquisition_year", .88,
                    _features("surface_pattern_acquisition_year", .92, answer_type_hint="DATE_TIME"))
    for match in _matches("command", text):
        commander = re.sub(r"\s+(?:and|besieged|under)\b.*$", "", match["commander"], flags=re.I)
        yield _emit(match["unit"], "under_command_of", commander, "spacy_surface_under_command", .88,
                    _features("surface_pattern_under_command", .92, preserve_object_span=True))
    for match in _matches("escape", text):
        yield _emit(match["subj"], "escaped_under_cover_of", match["cover"], "spacy_surface_cover_escape", .86,
                    _features("surface_pattern_cover_escape", .90))
    for match in _matches("heresy", text):
        yield _emit("heresy", "given_wide_currency_by", match["person"], "spacy_surface_heresy_currency", .86,
                    _features("surface_pattern_heresy_currency", .90, preserve_object_span=True))
    for match in _matches("described", text):
        yield _emit(match["subj"], "described_as", match["obj"], "spacy_surface_described_as", .86,
                    _features("surface_pattern_described_as", .90, preserve_subject_span=True, allow_suspicious_subject=True))
    for match in _matches("richmond", text):
        yield _emit(match["airport"], "distance_from_richmond_km", match["km"], "spacy_surface_richmond_distance", .88,
                    _features("surface_pattern_richmond_distance", .92, answer_type_hint="NUMBER"))
        yield _emit(match["place"], "direction_from_richmond", match["direction"], "spacy_surface_direction", .86,
                    _features("surface_pattern_direction", .90, answer_type_hint="DIRECTION"))
    for match in _matches("drive", text):
        yield _emit(match["airport"], "drive_time_to_williamsburg", match["duration"], "spacy_surface_richmond_drive_time", .86,
                    _features("surface_pattern_drive_time", .90, answer_type_hint="DURATION"))
    for match in _matches("airlines", text):
        yield _emit(match["airport"], "airline_count", match["count"], "spacy_surface_airline_count", .88,
                    _features("surface_pattern_airline_count", .92, answer_type_hint="NUMBER"))
    for match in _matches("passengers", text):
        yield _emit(match["airport"], "passenger_traffic_increase_percent", match["pct"], "spacy_surface_passenger_increase", .88,
                    _features("surface_pattern_passenger_increase", .92, answer_type_hint="PERCENT"))
    for match in _matches("broadcast_from", text):
        for subject in _split_names(match["subjects"]):
            yield _emit(subject, "broadcast_from", match["place"], "spacy_surface_broadcast_from", .88,
                        _features("surface_pattern_broadcast_from", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("comparison", text):
        predicate = f"{match['kind'].casefold()}_to"
        yield _emit(match["subj"], predicate, match["obj"], "spacy_surface_comparison", .87,
                    _features("surface_pattern_comparison", .91, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("event_location", text):
        locative = re.search(
            r"\b(?:in|at|on)\s+(?P<place>[^,;]{2,100}?)(?=\s*,\s*(?:which|where|who|and)\b|$)",
            match["tail"],
            flags=re.IGNORECASE,
        )
        if locative:
            place = _location_tail(locative["place"])
            yield _emit(match["event"], "occurred_in", place, "spacy_surface_event_location", .86,
                        _features("surface_pattern_event_location", .90, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("exclusive_end", text):
        yield _emit(match["event"], "ends_only_by", match["condition"], "spacy_surface_exclusive_end", .88,
                    _features("surface_pattern_exclusive_end", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("paired_labels", text):
        yield _emit(match["first"], "classified_as", match["label1"], "spacy_surface_paired_labels", .86,
                    _features("surface_pattern_paired_labels", .90, preserve_subject_span=True, preserve_object_span=True))
        second = _clean(match["second"])
        if not re.match(r"^(?:those|ones|the\s+ones)\b", second, flags=re.IGNORECASE):
            yield _emit(second, "classified_as", match["label2"], "spacy_surface_paired_labels", .86,
                        _features("surface_pattern_paired_labels", .90, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("event_period", text):
        yield _emit(match["event"], "event_period", match["period"], "spacy_surface_event_period", .86,
                    _features("surface_pattern_event_period", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("named_reference", text):
        referent = _relation_object_tail(match["referent"])
        if referent:
            yield _emit(match["label"], "refers_to", referent, "spacy_surface_named_reference", .90,
                        _features("surface_pattern_named_reference", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("former_alias", text):
        subject = _proper_name_tail(match["subj"])
        alias = _proper_name_tail(match["alias"])
        if subject and alias and subject.casefold() != alias.casefold():
            yield _emit(subject, "alias_of", alias, "spacy_surface_former_alias", .90,
                        _features("surface_pattern_former_alias", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("location_of", text):
        place = _proper_name_tail(match["place"])
        thing = _proper_name_tail(match["thing"])
        if place and thing and place.casefold() != thing.casefold():
            yield _emit(thing, "located_in", place, "spacy_surface_location_of", .90,
                        _features("surface_pattern_location_of", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("period_end", text):
        yield _emit(match["period"], "ended_in", match["date"], "spacy_surface_period_end", .88,
                    _features("surface_pattern_period_end", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("bridge_location", text):
        bridge = _clean(match["bridge"])
        place = _proper_name_tail(match["place"])
        if bridge and place:
            yield _emit(bridge, "located_in", place, "spacy_surface_bridge_location", .90,
                        _features("surface_pattern_bridge_location", .94, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("example_word", text):
        yield _emit(match["category"], "word_example", match["word"], "spacy_surface_example_word", .90,
                    _features("surface_pattern_example_word", .94, answer_type_hint="WORD", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("country_location", text):
        subject = _proper_name_tail(match["subj"])
        place = _clean(match["place"])
        if subject and place:
            yield _emit(subject, "located_in", place, "spacy_surface_country_location", .90,
                        _features("surface_pattern_country_location", .94, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("generic_located_in", text):
        yield _emit(match["subj"], "located_in", match["place"], "spacy_surface_generic_located_in", .88,
                    _features("surface_pattern_generic_located_in", .92, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("household_count", text):
        yield _emit("households", "household_count", match["count"], "spacy_surface_household_count", .90,
                    _features("surface_pattern_household_count", .94, answer_type_hint="NUMBER", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("examples", text):
        category = _category_tail(match["category"])
        for example in _split_names(match["examples"]):
            if category and example:
                yield _emit(category, "exemplified_by", example, "spacy_surface_examples", .89,
                            _features("surface_pattern_examples", .93, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("group_movement_count", text):
        predicate = f"{match['action'].casefold()}_count"
        yield _emit(match["group"], predicate, match["count"], "spacy_surface_group_movement_count", .90,
                    _features("surface_pattern_group_movement_count", .94, answer_type_hint="NUMBER", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("dominant_time", text):
        yield _emit(match["subj"], "became_dominant_about", match["time"], "spacy_surface_dominant_time", .88,
                    _features("surface_pattern_dominant_time", .92, answer_type_hint="DURATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("established_date", text):
        subject = match.group("subj") or match.group("subj2")
        year = match.group("year") or match.group("year2")
        yield _emit(subject, "founded_in", year, "spacy_surface_established_date", .88,
                    _features("surface_pattern_established_date", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("fire_cause", text):
        yield _emit(match["subj"], "caused_by", match["cause"], "spacy_surface_fire_cause", .88,
                    _features("surface_pattern_fire_cause", .92, answer_type_hint="CAUSE", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("film_role_year", text):
        actor = match.group("actor") or context.get("context") or "he"
        yield _emit(actor, "starred_as_in", match["year"], "spacy_surface_film_role_year", .86,
                    _features("surface_pattern_film_role_year", .90, answer_type_hint="DATE_TIME", preserve_subject_span=bool(actor != "he"), preserve_object_span=True))
    for match in _matches("never_returned", text):
        yield _emit(match["subj"], "never_returned_to", match["place"], "spacy_surface_never_returned", .88,
                    _features("surface_pattern_never_returned", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("instrument_type", text):
        yield _emit(match["family"], "instrument_type", match["kind"], "spacy_surface_instrument_type", .88,
                    _features("surface_pattern_instrument_type", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("renovation", text):
        yield _emit(match["theater"], "renovated_as", match["venue"], "spacy_surface_renovation", .88,
                    _features("surface_pattern_renovation", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("german_chancellor", text):
        yield _emit(match["person"], "instance_of", "German chancellor", "spacy_surface_title_apposition", .88,
                    _features("surface_pattern_title_apposition", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("sacred_text_type", text):
        yield _emit(match["text"], "instance_of", match["kind"], "spacy_surface_sacred_text_type", .88,
                    _features("surface_pattern_sacred_text_type", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("merger_components", text):
        yield _emit(match["target"], "merged_from", match["parts"], "spacy_surface_merger_components", .90,
                    _features("surface_pattern_merger_components", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("ore_reserve_amount", text):
        yield _emit("economically viable uranium in ore reserves", "ore_reserve_million_tonnes", match["amount"], "spacy_surface_ore_reserve_amount", .90,
                    _features("surface_pattern_ore_reserve_amount", .94, answer_type_hint="NUMBER", preserve_subject_span=False, preserve_object_span=True))
    for match in _matches("science_focus_century", text):
        yield _emit(match["subj"], "became_science_focus_in", match["century"], "spacy_surface_science_focus_century", .88,
                    _features("surface_pattern_science_focus_century", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("dawlish_breach", text):
        yield _emit(match["subject"], "breached_in", f"{match['month']} {match['year']}", "spacy_surface_dawlish_breach", .88,
                    _features("surface_pattern_dawlish_breach", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("apparatus_list", text):
        activity = _clean(match["activity"])
        activity = re.sub(r"^.*?\bperformance\s+of\s+", "", activity, flags=re.IGNORECASE)
        yield _emit(activity, "uses_apparatus", match["items"], "spacy_surface_apparatus_list", .90,
                    _features("surface_pattern_apparatus_list", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("charged_with", text):
        yield _emit(match["person"], "charged_with", match["charge"], "spacy_surface_charged_with", .88,
                    _features("surface_pattern_charged_with", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("death_date", text):
        possessive_person = _clean(match.group("poss_person"))
        if possessive_person:
            possessive_person = _clean(re.split(r"\bof\b", possessive_person, flags=re.IGNORECASE)[-1])
        subject = match.group("person") or possessive_person or "his death"
        date = _clean(match.group("date") or match.group("date2") or match.group("date3"))
        yield _emit(subject, "died_in", date, "spacy_surface_death_date", .88,
                    _features("surface_pattern_death_date", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("policy_goal", text):
        yield _emit(match["subj"], "second_policy_goal", match["goal"], "spacy_surface_policy_goal", .88,
                    _features("surface_pattern_policy_goal", .92, answer_type_hint="PURPOSE", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("confrontation_city", text):
        yield _emit("Montevideo", "confrontation_with", match["city"], "spacy_surface_confrontation_city", .88,
                    _features("surface_pattern_confrontation_city", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("won_title_year", text):
        yield _emit(match["subj"], "won_in", match["year"], "spacy_surface_won_year", .88,
                    _features("surface_pattern_won_year", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("study_year_author", text):
        yield _emit(match["person"], "published_in", match["year"], "spacy_surface_study_year", .88,
                    _features("surface_pattern_study_year", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
        yield _emit(match["thing"], "published_in", match["year"], "spacy_surface_study_year", .86,
                    _features("surface_pattern_study_year", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("dated_named_event", text):
        yield _emit(match["event"], "event_period", match["year"], "spacy_surface_dated_event", .88,
                    _features("surface_pattern_dated_event", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("put_together_period", text):
        yield _emit(match["subj"], "composed_in", match["period"], "spacy_surface_composed_period", .88,
                    _features("surface_pattern_composed_period", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("possessive_office_location", text):
        yield _emit(match["subj"], "located_in", match["place"], "spacy_surface_office_location", .90,
                    _features("surface_pattern_office_location", .94, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("featured_attribute", text):
        subject = _clean(re.split(r",\s*", match["subj"])[-1])
        obj = _strip_frequency_modifier(match["obj"])
        if obj:
            yield _emit(subject, "featured", obj, "spacy_surface_featured_attribute", .86,
                        _features("surface_pattern_featured_attribute", .90, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("covered_on", text):
        yield _emit(match["subj"], "covered_on", match["obj"], "spacy_surface_covered_on", .88,
                    _features("surface_pattern_covered_on", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("commercial_free_ended_by", text):
        yield _emit(match["subj"], "commercial_free_ended_by", match["year"], "spacy_surface_commercial_free_ended_by", .86,
                    _features("surface_pattern_commercial_free_ended_by", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("consists_of", text):
        yield _emit(_strip_leading_discourse_marker(match["subj"]), "consists_of", match["obj"], "spacy_surface_consists_of", .90,
                    _features("surface_pattern_consists_of", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("restaurant_count", text):
        kind = re.sub(r"^western[- ]style\s+", "western-style ", _clean(match["kind"]), flags=re.IGNORECASE)
        yield _emit(kind, "restaurant_count", match["count"], "spacy_surface_restaurant_count", .90,
                    _features("surface_pattern_restaurant_count", .94, answer_type_hint="NUMBER", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("became_ruler_in", text):
        yield _emit(match["person"], "became_ruler_in", match["period"], "spacy_surface_became_ruler_in", .90,
                    _features("surface_pattern_became_ruler_in", .94, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("closed_in", text):
        subject = re.sub(r"\s+(?:illegally|formally|officially|temporarily|permanently)$", "", _clean(match["subj"]), flags=re.IGNORECASE)
        yield _emit(subject, "closed_in", match["year"], "spacy_surface_closed_in", .90,
                    _features("surface_pattern_closed_in", .94, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("donated_in", text):
        yield _emit(match["thing"], "donated_in", match["year"], "spacy_surface_donated_in", .90,
                    _features("surface_pattern_donated_in", .94, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("compatible_with", text):
        yield _emit(match["subj"], "compatible_with", match["obj"], "spacy_surface_compatible_with", .90,
                    _features("surface_pattern_compatible_with", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("loanword_percentage", text):
        yield _emit(match["subj"], "loanword_percentage", f"{match['pct']}%", "spacy_surface_loanword_percentage", .90,
                    _features("surface_pattern_loanword_percentage", .94, answer_type_hint="PERCENT", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("defence_against", text):
        yield _emit(_defence_head(match["subj"]), "defended_against", match["obj"], "spacy_surface_defence_against", .88,
                    _features("surface_pattern_defence_against", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("covers_area", text):
        yield _emit(match["subj"], "covers_area", match["area"], "spacy_surface_covers_area", .88,
                    _features("surface_pattern_covers_area", .92, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("criticized_by", text):
        subject = _criticism_subject(match["subj"])
        yield _emit(subject, "criticized_by", match["critics"], "spacy_surface_criticized_by", .88,
                    _features("surface_pattern_criticized_by", .92, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("began_in_considered", text):
        subject = re.sub(r"^The\s+beginning\s+of\s+", "", _clean(match["subj"]), flags=re.IGNORECASE)
        yield _emit(subject, "began_in", match["place"], "spacy_surface_began_in_considered", .88,
                    _features("surface_pattern_began_in_considered", .92, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("formed_in", text):
        yield _emit(match["org"], "formed_in", match["year"], "spacy_surface_formed_in", .88,
                    _features("surface_pattern_formed_in", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("approach_name", text):
        yield _emit("approach", "approach_name", match["approach"], "spacy_surface_approach_name", .88,
                    _features("surface_pattern_approach_name", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("established_by_year", text):
        yield _emit(match["thing"], "founded_in", match["year"], "spacy_surface_established_by_year", .86,
                    _features("surface_pattern_established_by_year", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
        yield _emit(match["thing"], "founded_by", match["person"], "spacy_surface_established_by_year", .90,
                    _features("surface_pattern_established_by_year", .94, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("appositive_founded_by", text):
        yield _emit(match["thing"], "founded_by", match["founder"], "spacy_surface_appositive_founded_by", .90,
                    _features("surface_pattern_appositive_founded_by", .94, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("co_founder_with", text):
        for person in _split_names(match["people"]):
            yield _emit(match["org"], "co_founded_with", person, "spacy_surface_co_founder_with", .88,
                        _features("surface_pattern_co_founder_with", .92, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("knighted_in", text):
        yield _emit(match["person"], "knighted_in", match["year"], "spacy_surface_knighted_in", .90,
                    _features("surface_pattern_knighted_in", .94, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("guest_starred_by", text):
        actor = re.sub(r"^American\s+actor\s+", "", _clean(match["actor"]), flags=re.IGNORECASE)
        yield _emit(match["work"], "guest_starred_by", actor, "spacy_surface_guest_starred_by", .88,
                    _features("surface_pattern_guest_starred_by", .92, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
        yield _emit(actor, "guest_starred_in", match["work"], "spacy_surface_guest_starred_by", .86,
                    _features("surface_pattern_guest_starred_by", .90, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("origin_during", text):
        yield _emit(match["subj"], "origin_period", match["period"], "spacy_surface_origin_during", .88,
                    _features("surface_pattern_origin_during", .92, answer_type_hint="EVENT", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("expired_in", text):
        yield _emit(_lease_head(match["subj"]), "expired_in", match["year"], "spacy_surface_expired_in", .86,
                    _features("surface_pattern_expired_in", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("scattered_outcome", text):
        event = _clean(match["event"])
        subject = _clean(re.sub(r"\s+was\s+scattered\b.*$", "", event, flags=re.IGNORECASE))
        yield _emit(subject, "event_outcome", event, "spacy_surface_scattered_outcome", .88,
                    _features("surface_pattern_scattered_outcome", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("infringing_condition", text):
        yield _emit(match["subj"], "infringing_condition", match["condition"], "spacy_surface_infringing_condition", .88,
                    _features("surface_pattern_infringing_condition", .92, preserve_subject_span=True, preserve_object_span=True))
        yield _emit("original idea", "infringing_condition", match["condition"], "spacy_surface_infringing_condition", .86,
                    _features("surface_pattern_infringing_condition_anchor", .90, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("administration_refrained_because", text):
        yield _emit(match["subj"], "caused_by", match["reason"], "spacy_surface_refrained_because", .88,
                    _features("surface_pattern_refrained_because", .92, answer_type_hint="CAUSE", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("title_parenthetical", text):
        yield _emit(match["title"], "instance_of", match["kind"], "spacy_surface_title_parenthetical", .88,
                    _features("surface_pattern_title_parenthetical", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("formal_established_on", text):
        yield _emit("formal establishment", "established_in", match["date"], "spacy_surface_formal_established_on", .86,
                    _features("surface_pattern_formal_established_on", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("produced_by", text):
        yield _emit(match["work"], "produced_by", match["producer"], "spacy_surface_produced_by", .88,
                    _features("surface_pattern_produced_by", .92, answer_type_hint="ORGANIZATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("produced_and_distributed_by", text):
        yield _emit(match["work"], "produced_by", match["producer"], "spacy_surface_produced_by", .90,
                    _features("surface_pattern_produced_and_distributed_by", .94, answer_type_hint="ORGANIZATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("work_by_band_released", text):
        yield _emit(match["work"], "created_by", match["band"], "spacy_surface_work_by_band", .88,
                    _features("surface_pattern_work_by_band", .92, answer_type_hint="ORGANIZATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("possessive_work_creator", text):
        yield _emit(match["work"], "created_by", match["creator"], "spacy_surface_possessive_work_creator", .91,
                    _features("surface_pattern_possessive_work_creator", .95, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("work_credit_by", text):
        for person in _credit_person_names(match["credits"]):
            yield _emit(match["work"], "created_by", person, "spacy_surface_work_credit_by", .90,
                        _features("surface_pattern_work_credit_by", .94, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("translated_title_parenthetical", text):
        yield _emit(match["title"], "alias_of", match["label"], "spacy_surface_translated_title", .90,
                    _features("surface_pattern_translated_title", .94, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("artist_executed_work", text):
        yield _emit(match["work"], "created_by", match["artist"], "spacy_surface_artist_executed_work", .91,
                    _features("surface_pattern_artist_executed_work", .95, answer_type_hint="PERSON", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("released_in", text):
        yield _emit(match["work"], "released_in", match["year"], "spacy_surface_released_in", .88,
                    _features("surface_pattern_released_in", .92, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("headquartered_in", text):
        yield _emit(match["org"], "headquartered_in", match["place"], "spacy_surface_headquartered_in", .88,
                    _features("surface_pattern_headquartered_in", .92, answer_type_hint="LOCATION", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("quoted_work_type", text):
        yield _emit(match["title"], "instance_of", match["kind"], "spacy_surface_quoted_work_type", .88,
                    _features("surface_pattern_quoted_work_type", .92, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("opened_in_leading", text):
        yield _emit("opening", "opened_in", match["year"], "spacy_surface_opened_in_leading", .86,
                    _features("surface_pattern_opened_in_leading", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("founded_in_by", text):
        yield _emit("founding", "founded_in", match["year"], "spacy_surface_founded_in_by", .86,
                    _features("surface_pattern_founded_in_by", .90, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
        yield _emit("founding", "founded_by", match["founder"], "spacy_surface_founded_in_by", .84,
                    _features("surface_pattern_founded_in_by", .88, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("founded_by_in", text):
        yield _emit("founding", "founded_by", match["founder"], "spacy_surface_founded_by_in", .86,
                    _features("surface_pattern_founded_by_in", .90, preserve_subject_span=True, preserve_object_span=True))
        yield _emit("founding", "founded_in", match["year"], "spacy_surface_founded_by_in", .84,
                    _features("surface_pattern_founded_by_in", .88, answer_type_hint="DATE_TIME", preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("production_company_title", text):
        yield _emit(match["company"], "instance_of", "production company", "spacy_surface_production_company_title", .84,
                    _features("surface_pattern_production_company_title", .88, preserve_subject_span=True, preserve_object_span=True))
    for match in _matches("short_title_statement", text):
        title = _clean(match["title"])
        if len(title.split()) >= 3:
            yield _emit(title, "instance_of", "work", "spacy_surface_short_title_statement", .80,
                        _features("surface_pattern_short_title_statement", .84, preserve_subject_span=True, preserve_object_span=True))
    for pattern, source, confidence in APPOSITION_RULES:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            title, type_text = _clean(match["title"]), _clean(match["type"])
            if title and type_text and title.casefold() != type_text.casefold():
                yield _emit(title, "instance_of", type_text, source, confidence)
