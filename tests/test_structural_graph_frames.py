import os

os.environ.setdefault("TRAINMCQ_USE_REBEL", "0")
os.environ.setdefault("TRAINMCQ_ALLOW_MODEL_DOWNLOADS", "0")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from trainmcq_pipeline.candidate_generation import generate_triple_candidates
from trainmcq_pipeline.candidate_scoring import score_triple
from trainmcq_pipeline.candidate_validation import validate_triple


def valid_triples(sentence):
    candidates, _ = generate_triple_candidates([sentence])
    output = []
    for candidate in candidates:
        candidate = validate_triple(candidate)
        if not candidate.valid:
            continue
        candidate = score_triple(candidate)
        output.append((
            candidate.subject_text,
            candidate.predicate_text,
            candidate.object_text,
            candidate.source,
            round(candidate.final_score, 3),
        ))
    return output


def assert_has_frame(triples, subject, predicate, obj):
    expected = (subject.casefold(), predicate.casefold(), obj.casefold())
    actual = {
        (subject.casefold(), predicate.casefold(), obj.casefold())
        for subject, predicate, obj, _, _ in triples
    }
    assert expected in actual, triples


def test_referred_to_as_keeps_answer_phrase():
    triples = valid_triples(
        "The species that are hunted are referred to as game or prey and are usually mammals and birds."
    )
    assert_has_frame(triples, "The species", "refer as", "game or prey")


def test_temporal_modifier_attaches_date_to_direct_object():
    triples = valid_triples(
        "Chopin lived until he left Warsaw in 1830.[n 6]"
    )
    assert_has_frame(triples, "Warsaw", "leave in", "1830")


def test_attributive_value_modifier_keeps_price_phrase():
    triples = valid_triples(
        "Saul Solomon issued a 70,560 copper tokens worth a halfpenny each Payable at St Helena."
    )
    assert_has_frame(triples, "a 70,560 copper tokens", "worth", "a halfpenny")


def test_nominal_apposition_links_title_to_name():
    triples = valid_triples(
        "Egyptian President Anwar Sadat had a mother who was a dark-skinned Nubian Sudanese woman."
    )
    assert_has_frame(triples, "Egyptian President", "apposition", "Anwar Sadat")


def test_nominal_preposition_links_near_location():
    triples = valid_triples(
        "The Argo-Saronic Islands are in the Saronic gulf near Athens."
    )
    assert_has_frame(triples, "the Saronic gulf", "near", "Athens")


def test_participial_modifier_links_date_and_agent():
    triples = valid_triples(
        "The Jardin des Plantes was the first botanical garden in Paris, created in 1626 by Louis XIII's doctor Guy de La Brosse."
    )
    assert_has_frame(triples, "The Jardin des Plantes", "create in", "1626")
    assert_has_frame(triples, "The Jardin des Plantes", "created_by", "Guy de La Brosse")
