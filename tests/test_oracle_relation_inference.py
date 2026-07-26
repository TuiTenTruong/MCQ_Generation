import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trainmcq_pipeline.qa_graph_alignment import (
    _infer_oracle_relation_info,
    _oracle_anchor_surface,
    relation_specificity,
)


def assert_relation(question, evidence, answer, expected):
    info = _infer_oracle_relation_info(question, evidence, answer)
    assert info["relation"] == expected, (question, info)
    assert info["repair_quality"] in {"exact", "semantic"}, (question, info)


def test_oracle_relation_inference_rules():
    assert_relation(
        "What are the three modes of transport available on Cyprus?",
        "Available modes of transport are by road, sea and air.",
        "road, sea and air",
        "transport_mode",
    )
    assert_relation(
        "What was the effect of the Battle of Hakusukinoe?",
        "The battle led to a Japanese retreat from Korean affairs.",
        "a Japanese retreat from Korean affairs",
        "effect",
    )
    assert_relation(
        "In what year did SCA buy CBS Records?",
        "On November 17, 1987, SCA acquired CBS Records.",
        "1987",
        "buy_in",
    )
    assert_relation(
        "Who conducted a study on comprehensive schools?",
        "According to a study done by Helmut Fend, comprehensive schools did not help.",
        "Helmut Fend",
        "conduct_by",
    )
    assert_relation(
        "What did Section 215 of the Patriot Act allow the FBI to search?",
        "Section 215 allowed the FBI to search a person's business, bookstore, and library records.",
        "a person's business, bookstore, and library records",
        "search_target",
    )
    assert_relation(
        "By whom was the phonautograph patented?",
        "The phonautograph, patented by LÃ©on Scott in 1857, used a vibrating diaphragm.",
        "LÃ©on Scott",
        "patent_by",
    )
    assert_relation(
        "How many people worked at the tuna loining plant?",
        "The plant had more than 400 employees.",
        "400",
        "employee_count",
    )
    assert_relation(
        "What was Anthony Munday's play?",
        "Anthony Munday's play The Downfall and The Death of Robert Earl of Huntington portrays John.",
        "The Downfall and The Death of Robert Earl of Huntington",
        "play",
    )
    assert_relation(
        "What is transpiration?",
        "Transpiration is the transport of water within plant tissues.",
        "the transport of water within plant tissues",
        "defined_as",
    )
    assert_relation(
        "When will reflections not be coherent?",
        "If the ground has irregularities, reflections will not be coherent.",
        "ground has irregularities",
        "condition_for",
    )


def test_generated_relation_specificity_is_not_low():
    assert relation_specificity("conduct_by")[1] == "medium"
    assert relation_specificity("transport_mode")[1] == "medium"
    assert relation_specificity("attribute")[1] == "low"


def test_oracle_relation_uses_dynamic_path():
    info = _infer_oracle_relation_info(
        "What was the effect of the Battle of Hakusukinoe?",
        "Following the Battle of Hakusukinoe against Tang China and Silla in 663 AD that led to a Japanese retreat from Korean affairs.",
        "a Japanese retreat from Korean affairs",
    )
    assert info["relation_source"].startswith("dynamic_"), info


def test_possessive_anchor_trim():
    assert (
        _oracle_anchor_surface(
            "Anthony Munday's play",
            "What was Anthony Munday's play?",
            "Anthony Munday's play The Downfall and The Death of Robert Earl of Huntington portrays John.",
        )
        == "Anthony Munday"
    )


if __name__ == "__main__":
    test_oracle_relation_inference_rules()
    test_generated_relation_specificity_is_not_low()
    test_oracle_relation_uses_dynamic_path()
    test_possessive_anchor_trim()
    print("oracle relation inference tests passed")

