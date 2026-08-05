"""Build configs/relation_registry.yaml from a closed canonical relation table.

The extractor emits an open predicate vocabulary (3.4k distinct labels over 18k
fact edges).  That is unusable as a schema: the top 100 labels covered under 50%
of edges, 14% of edges carried a bare preposition, and WordNet/Wikidata lookups
in the distractor stage have nothing stable to key on.

This script defines a closed vocabulary and the alias sets that map observed
predicates onto it, then emits the registry consumed by
``trainmcq_pipeline.pipeline_config.relation_entry``.

Predicates that do not map are not silently kept: they resolve to
``open_relation`` with ``mcq_enabled: false``, so they stay in the graph for
context but never become a question target.

Usage:
    python build_relation_registry.py [--shard <dir>] [--out configs/relation_registry.yaml]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Closed canonical vocabulary.
#
# family        - coarse grouping used for scoring and distractor strategy
# aliases       - observed predicate labels that normalise onto this relation
# inverse       - canonical id of the inverse relation, when one exists
# domain/range  - node types the endpoints are expected to carry
# question_types- wh-forms this relation can legitimately produce
# ---------------------------------------------------------------------------

RELATIONS = {
    # -- identity -----------------------------------------------------------
    "instance_of": dict(
        family="identity", domain=["CONCEPT", "ENTITY"], range=["CONCEPT"],
        question_types=["WHAT_DEFINITION", "WHICH_OBJECT"],
        aliases=["instance of", "be", "is a", "type of", "kind of", "classify", "classified_as",
                 "classify as", "categorise as", "categorize as", "consider", "consider as",
                 "recognize as", "recognise as", "recognize_as", "become", "became",
                 "regard", "regarded",
                 "regard as", "regarded as"]),
    "subclass_of": dict(
        family="identity", domain=["CONCEPT"], range=["CONCEPT"],
        question_types=["WHAT_DEFINITION"],
        aliases=["subclass of", "subclass", "be subclass of", "subtype of"]),
    "alias_of": dict(
        family="identity", domain=["ENTITY"], range=["ENTITY"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["alias of", "same as", "be same as", "also known as", "also know as",
                 "know as", "known as", "nickname", "nickname of", "call", "called",
                 "refer", "refer as", "refer to", "refers_to", "acronym for", "stand for"]),
    "defined_as": dict(
        family="identity", domain=["CONCEPT"], range=["CONCEPT"],
        question_types=["WHAT_DEFINITION"],
        aliases=["defined as", "define", "defined", "define as", "definition", "mean", "means", "denote"]),
    "described_as": dict(
        family="identity", domain=["ENTITY"], range=["ATTRIBUTE"],
        question_types=["WHAT_OBJECT"],
        aliases=["described as", "describe as", "describe", "characterise as", "characterize as",
                 "reflect", "reflected", "represent by", "represented by"]),
    "exemplified_by": dict(
        family="identity", domain=["CONCEPT", "ENTITY"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["exemplified by", "exemplify by", "example of", "examples include",
                 "such as", "illustrated by"]),
    "named_after": dict(
        family="identity", domain=["ENTITY"], range=["ENTITY", "PERSON"],
        question_types=["WHO", "WHAT_OBJECT"],
        aliases=["named after", "name after", "call after", "name for", "named for"]),
    "has_name": dict(
        family="identity", domain=["ENTITY"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT"],
        aliases=["name", "title", "designation", "design named", "design_named"]),
    "apposition": dict(
        family="identity", domain=["ENTITY"], range=["ENTITY"],
        question_types=["WHO", "WHAT_OBJECT"], mcq_enabled=False,
        aliases=["apposition", "appositive", "appositive of"]),

    # -- partonomy ----------------------------------------------------------
    "has_part": dict(
        family="partonomy", domain=["CONCEPT", "ENTITY"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT", "HOW_MANY"],
        aliases=["have part", "has part", "include", "includes", "contain", "contains",
                 "comprise", "comprises", "come with", "include in", "include as",
                 "include for", "contain of", "comprise in", "form of"]),
    "consists_of": dict(
        family="partonomy", domain=["CONCEPT"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT"],
        aliases=["consists of", "consist of", "consist", "made up of", "composed of",
                 "be composed of", "divide", "divide into", "divided between", "divide between"]),
    "member_of": dict(
        family="partonomy", domain=["PERSON", "ORGANIZATION"], range=["ORGANIZATION"],
        question_types=["WHICH_ORGANIZATION", "WHAT_OBJECT"], inverse="has_member",
        aliases=["member of", "belong to", "belong", "affiliate", "affiliated with",
                 "associate with", "associated with", "join", "part of"]),

    # -- spatial ------------------------------------------------------------
    "located_in": dict(
        family="spatial", domain=["ENTITY"], range=["LOCATION"],
        question_types=["WHERE", "WHICH_LOCATION"],
        aliases=["located in", "locate in", "be in", "be at", "locate", "located",
                 "situate", "situate in", "situated in", "situate on", "situated on",
                 "locate on", "located on", "locate at", "located at", "lie", "lies", "lie in", "sit in",
                 "sit of", "stand in", "find in", "found in", "occupy", "live in", "reside in",
                 "locate between", "located between", "set in", "stay in", "remain in",
                 "exist in", "develop in", "become in"]),
    "near": dict(
        family="spatial", domain=["ENTITY"], range=["LOCATION"],
        question_types=["WHERE", "WHICH_LOCATION"],
        aliases=["near", "be near", "close to", "be close to", "adjacent to", "be adjacent to",
                 "in proximity to", "proximity to", "border", "borders", "surround by",
                 "surrounded by", "next to"]),
    "headquartered_in": dict(
        family="spatial", domain=["ORGANIZATION"], range=["LOCATION"],
        question_types=["WHERE", "WHICH_LOCATION"],
        aliases=["headquartered in", "headquarter in", "base in", "based in", "base",
                 "based", "operate from", "operates from"]),
    "origin_location": dict(
        family="spatial", domain=["ENTITY", "PERSON"], range=["LOCATION"],
        question_types=["WHERE", "WHICH_LOCATION"],
        # "derive from" belongs to influenced_by: in this corpus it is almost
        # always etymological or artistic derivation, not physical origin.
        aliases=["come from", "originate from", "originate in", "migrate from",
                 "hail from", "native to"]),

    # -- temporal -----------------------------------------------------------
    "event_date": dict(
        family="temporal", domain=["EVENT"], range=["DATE_TIME"],
        question_types=["WHEN"],
        aliases=["event date", "date", "year", "happen in", "happen on", "take place in",
                 "take place on", "occur in", "occur on", "occurred in", "hold in", "hold at",
                 "hold on", "conduct in", "conducted in", "conduct on", "air on", "schedule for"]),
    "born_in": dict(
        family="temporal", domain=["PERSON"], range=["DATE_TIME", "LOCATION"],
        question_types=["WHEN", "WHERE"],
        aliases=["born in", "bear in", "bear", "born", "birth", "birthday", "birth date",
                 "date of birth", "raise in", "raised in"]),
    "died_in": dict(
        family="temporal", domain=["PERSON"], range=["DATE_TIME", "LOCATION"],
        question_types=["WHEN", "WHERE"],
        aliases=["died in", "die in", "death", "death date", "date of death", "pass away in"]),
    "founded_in": dict(
        family="temporal", domain=["ORGANIZATION"], range=["DATE_TIME"],
        question_types=["WHEN"],
        # "found in" is deliberately absent: it is ambiguous between locating and
        # establishing, and normalize_predicate resolves it from the object type.
        aliases=["founded in", "establish", "established", "established in",
                 "establish in", "form in", "formed in", "form", "create in", "created in",
                 "begin in", "began in", "start in", "started in", "begin at", "inception",
                 "open", "opened", "open in", "opened in", "set up in"]),
    "released_in": dict(
        family="temporal", domain=["WORK_OF_ART", "PRODUCT"], range=["DATE_TIME"],
        question_types=["WHEN"],
        aliases=["released in", "release in", "release", "released", "release on",
                 "come out in", "debut in", "premiere in", "issue in"]),
    "published_in": dict(
        family="temporal", domain=["WORK_OF_ART"], range=["DATE_TIME"],
        question_types=["WHEN"],
        aliases=["published in", "publish in", "publish", "published", "print in", "printed in"]),
    "completed_in": dict(
        family="temporal", domain=["ENTITY"], range=["DATE_TIME"],
        question_types=["WHEN"],
        aliases=["completed in", "complete in", "be complete in", "finish in", "finished in"]),
    "ended_in": dict(
        family="temporal", domain=["EVENT"], range=["DATE_TIME"],
        question_types=["WHEN"],
        aliases=["ended in", "end in", "end with", "conclude in", "close in", "closed in",
                 "abolish in", "disband in", "expire in", "expired in",
                 "step in", "step down in", "stepped down in"]),
    "acquired_in": dict(
        family="temporal", domain=["ENTITY"], range=["DATE_TIME"],
        question_types=["WHEN"],
        aliases=["acquired in", "acquire in", "acquisition date", "acquisition year",
                 "buy in", "purchase in"]),
    "precedes": dict(
        family="temporal", domain=["EVENT"], range=["EVENT"], inverse="follows",
        question_types=["WHAT_OBJECT", "WHEN"],
        aliases=["precede", "precedes", "come before", "before", "follow by", "followed by"]),
    "follows": dict(
        family="temporal", domain=["EVENT"], range=["EVENT"], inverse="precedes",
        question_types=["WHAT_OBJECT", "WHEN"],
        aliases=["follow", "follows", "come after", "succeed", "after"]),

    # -- creation and authorship -------------------------------------------
    "created_by": dict(
        family="creation", domain=["WORK_OF_ART", "CONCEPT"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_PERSON"], inverse="creator_of",
        aliases=["created by", "create by", "creator", "make by", "made by", "coin by",
                 "coined by", "propose by", "proposed by", "introduce by", "introduced by"]),
    "written_by": dict(
        family="creation", domain=["WORK_OF_ART"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["written by", "write by", "author", "authored by", "penned by"]),
    "directed_by": dict(
        family="creation", domain=["WORK_OF_ART"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["directed by", "direct by", "director", "director of"]),
    "produced_by": dict(
        family="creation", domain=["WORK_OF_ART", "PRODUCT"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["produced by", "produce by", "producer", "manufacture by", "manufactured by",
                 "produce in", "produced in"]),
    "designed_by": dict(
        family="creation", domain=["ENTITY"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["designed by", "design by", "be design by", "architect"]),
    "composed_by": dict(
        family="creation", domain=["WORK_OF_ART"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["composed by", "compose by", "composer", "compose in", "composed in"]),
    "developed_by": dict(
        family="creation", domain=["PRODUCT", "CONCEPT"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["developed by", "develop by", "develop", "developed", "develop from",
                 "build by", "built by", "construct by", "constructed by"]),
    "published_by": dict(
        family="creation", domain=["WORK_OF_ART"], range=["ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["published by", "publish by", "publisher"]),
    "released_by": dict(
        family="creation", domain=["WORK_OF_ART", "PRODUCT"], range=["ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["released by", "release by", "issue by", "issued by", "distribute by"]),
    "founded_by": dict(
        family="creation", domain=["ORGANIZATION"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["founded by", "found by", "founder", "establish by", "established by",
                 "form by", "formed by", "co found with", "co founded with", "co_founded_with"]),
    "discovered_by": dict(
        family="creation", domain=["CONCEPT"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["discovered by", "discover by", "discover", "find by", "found by observation",
                 "identify by", "identified by"]),
    "invented_by": dict(
        family="creation", domain=["PRODUCT", "CONCEPT"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["invented by", "invent by", "invent", "patent by", "patented by"]),

    # -- participation ------------------------------------------------------
    "stars_in": dict(
        family="participation", domain=["PERSON"], range=["WORK_OF_ART"],
        question_types=["WHO", "WHICH_WORK_OF_ART"],
        aliases=["star", "stars", "star in", "starred in", "star as", "cast star",
                 "guest star in", "guest starred in", "act in", "appear in", "appears in",
                 "appear", "feature in", "featured in"]),
    "features": dict(
        family="participation", domain=["WORK_OF_ART"], range=["PERSON", "CONCEPT"],
        question_types=["WHO", "WHAT_OBJECT"],
        aliases=["feature", "features", "featured", "showcase", "present", "portray",
                 "display", "displays", "displayed"]),
    "plays_for": dict(
        family="participation", domain=["PERSON"], range=["ORGANIZATION"],
        question_types=["WHICH_ORGANIZATION", "WHO"],
        aliases=["play for", "plays for", "play in", "play on", "play at", "play as",
                 "sign for", "sign with", "sign on", "signed on"]),
    "plays": dict(
        family="participation", domain=["PERSON", "ORGANIZATION"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["play", "played", "plays"]),
    "performs_in": dict(
        family="participation", domain=["PERSON"], range=["EVENT", "LOCATION"],
        question_types=["WHERE", "WHAT_OBJECT"],
        aliases=["perform in", "performs in", "performed in", "perform at", "tour in"]),
    "participant": dict(
        family="participation", domain=["EVENT"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["participant", "participate in", "take part in", "involve in", "involved in",
                 "attend", "attended", "compete in", "fight in", "join in", "joined in",
                 "serve in", "served in"]),
    "incorporates": dict(
        family="partonomy", domain=["ENTITY", "CONCEPT"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["incorporate", "incorporates", "incorporated", "incorporate of", "incorporated of"]),
    "attempts": dict(
        family="participation", domain=["PERSON", "ORGANIZATION", "EVENT"], range=["EVENT", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["attempt", "attempts", "attempted"]),
    "consumes": dict(
        family="participation", domain=["PERSON", "ORGANIZATION", "ENTITY"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["consume", "consumes", "consumed"]),

    # -- person attributes --------------------------------------------------
    "has_occupation": dict(
        family="person_attribute", domain=["PERSON"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT", "WHO"],
        aliases=["have occupation", "has occupation", "occupation", "profession",
                 "have occupation in", "job", "career", "work as", "serve as", "served as",
                 "actor", "actress", "musician", "author of profession"]),
    "has_nationality": dict(
        family="person_attribute", domain=["PERSON"], range=["NORP", "LOCATION"],
        question_types=["WHAT_OBJECT", "WHICH_LOCATION"],
        aliases=["nationality", "citizenship", "country", "citizen of", "national of"]),
    "has_title": dict(
        family="person_attribute", domain=["PERSON"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT"],
        aliases=["title of", "hold title", "rank as", "styled as", "crowned"]),
    "educated_at": dict(
        family="person_attribute", domain=["PERSON"], range=["ORGANIZATION"],
        question_types=["WHERE", "WHICH_ORGANIZATION"],
        aliases=["educate at", "educated at", "study at", "studied at", "graduate from",
                 "graduated from", "attend school", "alumnus of"]),
    "spouse_of": dict(
        family="person_attribute", domain=["PERSON"], range=["PERSON"], inverse="spouse_of",
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["marry", "married", "marry to", "married to", "spouse", "wife of", "husband of"]),
    "parent_of": dict(
        family="person_attribute", domain=["PERSON"], range=["PERSON"], inverse="child_of",
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["parent of", "father of", "mother of"]),
    "child_of": dict(
        family="person_attribute", domain=["PERSON"], range=["PERSON"], inverse="parent_of",
        question_types=["WHO", "WHICH_PERSON"],
        aliases=["child of", "son of", "daughter of", "descendant of"]),

    # -- organisation and control ------------------------------------------
    "owned_by": dict(
        family="organisation", domain=["ENTITY"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"], inverse="owns",
        aliases=["owned by", "own by", "owner", "belong to owner", "acquire by", "acquired by"]),
    "led_by": dict(
        family="organisation", domain=["ORGANIZATION", "EVENT"], range=["PERSON"],
        question_types=["WHO", "WHICH_PERSON"], inverse="leads",
        aliases=["led by", "lead by", "leader", "head by", "headed by", "command by",
                 "commanded by", "under command of", "chair by", "chaired by", "govern by",
                 "administer by", "run by", "rule by", "ruled by", "captain"]),
    "operated_by": dict(
        family="organisation", domain=["ENTITY"], range=["ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["operated by", "operate by", "operate", "manage by", "managed by",
                 "maintain", "maintains", "maintained", "maintain by", "maintained by",
                 "serve by", "served by", "staff by", "staffed by"]),
    "held_by": dict(
        family="organisation", domain=["ENTITY", "CONCEPT"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["held by", "hold by", "remain with", "remained with", "retain by", "retained by"]),
    "employs": dict(
        family="organisation", domain=["ORGANIZATION"], range=["PERSON"],
        question_types=["WHO", "HOW_MANY"], inverse="employed_by",
        aliases=["employ", "employs", "hire", "hired", "employ by", "employed by"]),

    # -- causal -------------------------------------------------------------
    "caused_by": dict(
        family="causal", domain=["EVENT"], range=["EVENT", "CONCEPT"], inverse="results_in",
        question_types=["WHY_CAUSE", "WHAT_OBJECT"],
        aliases=["caused by", "cause by", "due to", "because of", "trigger by", "triggered by",
                 "attribute to", "blame on"]),
    "results_in": dict(
        family="causal", domain=["EVENT"], range=["EVENT", "CONCEPT"], inverse="caused_by",
        question_types=["WHAT_OBJECT", "WHY_CAUSE"],
        aliases=["result in", "results in", "lead to", "leads to", "cause", "causes",
                 "bring about", "produce result", "effect", "outcome", "event outcome"]),
    "influenced_by": dict(
        family="causal", domain=["ENTITY"], range=["ENTITY"], inverse="influences",
        question_types=["WHO", "WHAT_OBJECT"],
        aliases=["influenced by", "influence by", "influence", "inspire by", "inspired by",
                 "base on", "based on", "derive from", "derived from", "adapt from",
                 "borrow from", "borrowed from"]),
    "condition_for": dict(
        family="causal", domain=["CONCEPT"], range=["CONCEPT"],
        question_types=["WHEN", "WHY_CAUSE"],
        aliases=["condition for", "require", "requires", "depend on", "depends on",
                 "contingent on", "provided that"]),
    "enables": dict(
        family="causal", domain=["CONCEPT"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT", "WHY_CAUSE"],
        aliases=["enable", "enables", "allow", "allows", "permit", "make possible",
                 "contribute to", "encourage", "help", "promote"]),
    "provides": dict(
        family="causal", domain=["ENTITY", "ORGANIZATION", "CONCEPT"], range=["CONCEPT", "ENTITY"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["provide", "provides", "provided", "offer", "offers", "offered",
                 "grant", "grants", "granted", "support", "supports", "supported"]),
    "changes_to": dict(
        family="causal", domain=["ENTITY", "CONCEPT"], range=["ENTITY", "CONCEPT", "NUMBER"],
        question_types=["WHAT_OBJECT", "HOW_MANY"],
        aliases=["change to", "changes to", "changed to", "increase", "increases", "increased",
                 "increase from", "rise in", "reduce", "reduces", "reduced", "limit to",
                 "limited to", "extend", "extends", "extended", "extend to"]),
    "focuses_on": dict(
        family="causal", domain=["ENTITY", "CONCEPT"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["focus on", "focuses on", "focused on"]),

    # -- purpose and method -------------------------------------------------
    "used_for": dict(
        family="purpose", domain=["ENTITY"], range=["CONCEPT"],
        question_types=["WHY_PURPOSE", "WHAT_OBJECT"],
        aliases=["used for", "use for", "purpose", "serve purpose", "intended for",
                 "designed for", "build for", "built for", "apply to", "provide for"]),
    "used_as": dict(
        family="purpose", domain=["ENTITY"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT"],
        aliases=["used as", "use as", "function as", "act as", "serve"]),
    "used_in": dict(
        family="purpose", domain=["ENTITY"], range=["CONCEPT", "EVENT"],
        question_types=["WHERE", "WHAT_OBJECT"],
        aliases=["used in", "use in", "employ in", "apply in", "utilise in", "utilize in", "work on"]),
    "issued": dict(
        family="purpose", domain=["PERSON", "ORGANIZATION", "ENTITY"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["issue", "issued", "issues", "issue to", "issued to"]),
    "sent_to": dict(
        family="purpose", domain=["ENTITY", "CONCEPT"], range=["ENTITY", "LOCATION", "CONCEPT"],
        question_types=["WHERE", "WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["send to", "sent to", "send", "sent"]),
    "protected_from": dict(
        family="causal", domain=["ENTITY", "PERSON", "ORGANIZATION"], range=["CONCEPT", "EVENT"],
        question_types=["WHAT_OBJECT", "WHY_CAUSE"],
        aliases=["protect from", "protected from", "protects from"]),
    "made_of": dict(
        family="purpose", domain=["ENTITY"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT"],
        aliases=["made of", "make of", "made from", "construct from", "composed of material"]),
    "method_of": dict(
        family="purpose", domain=["CONCEPT"], range=["CONCEPT"],
        question_types=["HOW", "WHAT_OBJECT"],
        aliases=["method of", "technique for", "approach name", "approach for", "means of",
                 "conduct by method"]),
    "begins_with": dict(
        family="partonomy", domain=["ENTITY", "CONCEPT"], range=["ENTITY", "CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["begin with", "begins with", "began with", "start with", "starts with", "started with"]),

    # -- quantity -----------------------------------------------------------
    "has_count": dict(
        family="quantity", domain=["ENTITY"], range=["NUMBER"],
        question_types=["HOW_MANY"],
        aliases=["has count", "have count", "count", "number of", "total of", "airline count",
                 "citizen count", "employee count", "certification count", "retreat count",
                 "flee count", "area count"]),
    "has_value": dict(
        family="quantity", domain=["ENTITY"], range=["NUMBER"],
        question_types=["HOW_MUCH"],
        aliases=["has value", "have value", "worth", "value", "cost", "price", "revenue",
                 "profit", "earnings", "big value"]),
    "has_area": dict(
        family="quantity", domain=["LOCATION"], range=["NUMBER"],
        question_types=["HOW_MUCH", "HOW_MANY"],
        aliases=["area", "area of", "cover area", "size", "acreage"]),
    "has_population": dict(
        family="quantity", domain=["LOCATION"], range=["NUMBER"],
        question_types=["HOW_MANY"],
        aliases=["population", "population of", "inhabitant count", "resident count"]),
    "has_duration": dict(
        family="quantity", domain=["EVENT"], range=["DURATION"],
        question_types=["HOW_LONG"],
        aliases=["duration", "last for", "lasted", "span", "range from", "cover between"]),
    "has_rank": dict(
        family="quantity", domain=["ENTITY"], range=["NUMBER"],
        question_types=["HOW_MANY", "WHAT_OBJECT"],
        aliases=["rank", "rank in", "ranked", "rank as position", "place in ranking"]),

    # -- comparison and succession -----------------------------------------
    "replaced_by": dict(
        family="comparison", domain=["ENTITY"], range=["ENTITY"], inverse="replaces",
        question_types=["WHAT_OBJECT", "WHO"],
        aliases=["replaced by", "replace by", "replace", "succeed by", "succeeded by",
                 "supersede by", "replace in"]),
    "larger_than": dict(
        family="comparison", domain=["ENTITY"], range=["ENTITY"],
        question_types=["WHICH_OBJECT"],
        aliases=["larger than", "bigger than", "greater than", "exceed", "surpass"]),

    # -- communication ------------------------------------------------------
    "reported_by": dict(
        family="communication", domain=["CONCEPT"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["reported by", "report by", "announce", "announced", "announce by",
                 "announced by", "announce on", "declare", "declared", "declare in",
                 "state", "stated", "state by",
                 "according to", "accord to", "claim", "claimed", "claim by", "write about by"]),
    "described_in": dict(
        family="communication", domain=["CONCEPT"], range=["WORK_OF_ART"],
        question_types=["WHICH_WORK_OF_ART", "WHERE"],
        aliases=["described in", "describe in", "mention in", "mentioned in", "cite in",
                 "cited in", "record in", "recorded in", "document in"]),
    "awarded": dict(
        family="communication", domain=["PERSON", "WORK_OF_ART"], range=["CONCEPT"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["award", "awarded", "award to", "receive", "receives", "received",
                 "receive award", "receive with", "received with", "win", "won", "won in", "nominate for",
                 "nominated for", "honour with", "honor with"]),
    "accepts": dict(
        family="communication", domain=["PERSON", "ORGANIZATION", "ENTITY"], range=["CONCEPT", "ENTITY"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["accept", "accepts", "accepted"]),
    "adopts": dict(
        family="communication", domain=["PERSON", "ORGANIZATION", "ENTITY"], range=["CONCEPT", "ENTITY"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["adopt", "adopts", "adopted"]),
    "defeats": dict(
        family="participation", domain=["PERSON", "ORGANIZATION", "EVENT"], range=["PERSON", "ORGANIZATION", "LOCATION"],
        question_types=["WHO", "WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["defeat", "defeats", "defeated", "defeat in", "destroy", "destroys",
                 "destroyed", "capture", "captures", "captured", "kill", "kills", "killed",
                 "overrun", "overran", "overrun of"]),
    "hosts": dict(
        family="participation", domain=["ENTITY", "ORGANIZATION", "LOCATION"], range=["EVENT", "ENTITY"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["host", "hosts", "hosted"]),
    "loses": dict(
        family="participation", domain=["PERSON", "ORGANIZATION", "EVENT"], range=["PERSON", "ORGANIZATION", "ENTITY"],
        question_types=["WHO", "WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["lose", "loses", "lost"]),
    "wins_at": dict(
        family="participation", domain=["PERSON", "ORGANIZATION", "EVENT"], range=["LOCATION", "EVENT"],
        question_types=["WHERE", "WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["win at", "won at", "wins at"]),

    # -- active-voice counterparts ------------------------------------------
    # The extractor emits both voices ("X --direct--> film" and
    # "film --direct_by--> X").  Folding them into one canonical id would flip
    # edge direction, so each keeps its own entry linked by ``inverse``.
    "directs": dict(
        family="creation", domain=["PERSON"], range=["WORK_OF_ART"], inverse="directed_by",
        question_types=["WHICH_WORK_OF_ART", "WHAT_OBJECT"],
        aliases=["direct", "directed", "directs"]),
    "writes": dict(
        family="creation", domain=["PERSON"], range=["WORK_OF_ART"], inverse="written_by",
        question_types=["WHICH_WORK_OF_ART", "WHAT_OBJECT"],
        aliases=["write", "wrote", "writes", "author of work"]),
    "produces": dict(
        family="creation", domain=["PERSON", "ORGANIZATION"], range=["WORK_OF_ART", "PRODUCT"],
        inverse="produced_by", question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["produce", "produced", "produces", "manufacture", "manufactures"]),
    "creates": dict(
        family="creation", domain=["PERSON", "ORGANIZATION"], range=["WORK_OF_ART", "CONCEPT"],
        inverse="created_by", question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["create", "created", "creates", "introduce", "introduced", "introduces"]),
    "made_in": dict(
        family="creation", domain=["WORK_OF_ART", "PRODUCT", "ENTITY"], range=["LOCATION", "DATE_TIME"],
        question_types=["WHERE", "WHEN"],
        aliases=["make in", "made in"]),
    "builds": dict(
        family="creation", domain=["PERSON", "ORGANIZATION"], range=["ENTITY"],
        inverse="developed_by", question_types=["WHAT_OBJECT", "WHICH_STRUCTURE"],
        aliases=["build", "built", "builds", "construct", "constructs", "constructed",
                 "rebuild", "rebuilt", "rebuilds"]),
    "records": dict(
        family="creation", domain=["PERSON", "ORGANIZATION"], range=["WORK_OF_ART"],
        inverse="recorded_by", question_types=["WHAT_OBJECT", "WHICH_WORK_OF_ART"],
        aliases=["record", "records", "recorded"]),
    "recorded_by": dict(
        family="creation", domain=["WORK_OF_ART"], range=["PERSON", "ORGANIZATION"],
        inverse="records", question_types=["WHO", "WHICH_PERSON"],
        aliases=["recorded by", "record by"]),
    "leads": dict(
        family="organisation", domain=["PERSON"], range=["ORGANIZATION", "EVENT"],
        inverse="led_by", question_types=["WHAT_OBJECT", "WHICH_ORGANIZATION"],
        aliases=["lead", "leads", "led", "head", "heads", "command", "commands", "captains", "elect", "elected"]),
    "elected_by": dict(
        family="organisation", domain=["PERSON", "ORGANIZATION"], range=["PERSON", "ORGANIZATION"],
        question_types=["WHO", "WHICH_ORGANIZATION"],
        aliases=["elect by", "elected by"]),
    "elected_in": dict(
        family="temporal", domain=["PERSON", "ORGANIZATION"], range=["DATE_TIME", "LOCATION"],
        question_types=["WHEN", "WHERE"],
        aliases=["elect in", "elected in", "vote in", "voted in"]),
    "owns": dict(
        family="organisation", domain=["PERSON", "ORGANIZATION"], range=["ENTITY"],
        inverse="owned_by", question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["own", "owns", "owned"]),
    "houses": dict(
        family="partonomy", domain=["ENTITY", "LOCATION"], range=["ENTITY"],
        question_types=["WHAT_OBJECT", "WHICH_OBJECT"],
        aliases=["house", "houses", "housed", "design to house", "designed to house",
                 "be design to house", "accommodate"]),
    "sells": dict(
        family="organisation", domain=["PERSON", "ORGANIZATION"], range=["PRODUCT"],
        question_types=["WHAT_OBJECT"],
        aliases=["sell", "sells", "sold", "sold to", "sell to", "market"]),
}


# Predicates that carry no relational meaning.  They stay in the graph but can
# never be a question target.
STOP_PREDICATES = {
    "of", "in", "for", "by", "as", "with", "from", "to", "on", "at", "into", "over",
    "under", "about", "after", "before", "between", "during", "through", "against",
    "among", "within", "without", "than", "like", "near_generic", "per", "via",
    "be", "have", "do", "make", "put", "take", "give", "get", "go", "come", "show",
    "attribute", "relate", "involve", "represent", "consider_generic", "mean_generic",
    "hold", "run", "carry", "bring", "reach", "keep", "need", "use", "find", "know",
    "call_generic", "leave", "move", "change", "add", "set", "spend", "raise", "send",
    "meet", "enter", "sign", "gain", "visit", "achieve", "earn", "join_generic",
}


def _norm(text: str) -> str:
    return str(text or "").strip().casefold().replace(" ", "_")


def build_registry() -> dict:
    relations = {}
    seen_alias = {}
    for canonical_id, spec in RELATIONS.items():
        aliases = sorted({_norm(a) for a in spec.get("aliases", [])} - {canonical_id})
        for alias in aliases:
            if alias in seen_alias and seen_alias[alias] != canonical_id:
                raise SystemExit(
                    f"alias {alias!r} claimed by both {seen_alias[alias]!r} and {canonical_id!r}"
                )
            seen_alias[alias] = canonical_id
        relations[canonical_id] = {
            "canonical_id": canonical_id,
            "family": spec["family"],
            "aliases": aliases,
            "inverse": spec.get("inverse"),
            "domain": spec.get("domain", ["CONCEPT"]),
            "range": spec.get("range", ["CONCEPT"]),
            "question_types": spec.get("question_types", ["WHAT_OBJECT"]),
            "mcq_enabled": bool(spec.get("mcq_enabled", True)),
            "manual_prior": float(spec.get("manual_prior", 0.80)),
        }
    relations["open_relation"] = {
        "canonical_id": "open_relation",
        "family": "open",
        "aliases": sorted(STOP_PREDICATES),
        "inverse": None,
        "domain": ["CONCEPT"],
        "range": ["CONCEPT"],
        "question_types": ["WHAT_OBJECT"],
        "mcq_enabled": False,
        "manual_prior": 0.25,
    }
    return {
        "version": "trainmcq_relations_v1",
        "description": (
            "Closed relation vocabulary for question generation. Predicates outside "
            "this set resolve to open_relation and are excluded from MCQ targets."
        ),
        "relations": relations,
    }


def report_coverage(registry: dict, shard_dir: Path) -> None:
    path = shard_dir / "qa_oracle_graphs.jsonl"
    if not path.exists():
        print(f"(no shard at {path}, skipping coverage report)")
        return

    alias_to_canonical = {}
    for canonical_id, entry in registry["relations"].items():
        alias_to_canonical[canonical_id] = canonical_id
        for alias in entry["aliases"]:
            alias_to_canonical[alias] = canonical_id

    fact = collections.Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            for edge in json.loads(line)["graph"].get("edges", []) or []:
                if edge.get("edge_role") == "fact_relation":
                    fact[_norm(edge.get("predicate", ""))] += 1

    total = sum(fact.values())
    mapped = collections.Counter()
    unmapped = collections.Counter()
    for predicate, count in fact.items():
        canonical = alias_to_canonical.get(predicate)
        if canonical and registry["relations"][canonical]["mcq_enabled"]:
            mapped[canonical] += count
        elif canonical:
            unmapped[f"<disabled:{canonical}>"] += count
        else:
            unmapped[predicate] += count

    eligible = sum(mapped.values())
    print(f"\ncanonical relations : {len(registry['relations']) - 1}")
    print(f"fact edges          : {total}")
    print(f"mcq-eligible edges  : {eligible} ({100*eligible/max(total,1):.1f}%)")
    print(f"distinct canonicals hit: {len(mapped)}")
    print("\ntop mapped relations:")
    for canonical, count in mapped.most_common(20):
        print(f"   {canonical:22s} {count}")
    print("\ntop unmapped predicates (become open_relation):")
    for predicate, count in unmapped.most_common(25):
        print(f"   {predicate:28s} {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("configs/relation_registry.yaml"))
    parser.add_argument("--shard", type=Path, default=Path("kaggle_shards/question_alignment_2k_test"))
    args = parser.parse_args()

    import yaml

    registry = build_registry()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write("# Generated by build_relation_registry.py -- edit the table there, not here.\n")
        yaml.safe_dump(registry, handle, sort_keys=False, allow_unicode=True, width=100)
    print(f"wrote {args.out} ({len(registry['relations']) - 1} canonical relations)")

    report_coverage(registry, args.shard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
