import unittest

from build_question_plan_pool import (
    _direct_evidence_ambiguity_reason,
    _plan_contract_reason,
    _reachable_answer_nodes,
    _specific_plan_anchor,
    graph_from_payload,
    _specific_hard_endpoint,
)
from generate_question_stem_pool import prepare_plan_edge, select_balanced_plans
from generate_mcq_from_stems import (
    _select_semantically_distinct,
    _validated_candidates,
    augment_graph_with_catalog,
    build_corpus_node_catalog,
    stem_input_contract_reason,
    stem_to_question_data,
)
from report_graph_quality import _verified_compositional_target
from trainmcq_pipeline.candidate_generation import (
    TripleCandidate,
    generate_single_pass_dependency_frames,
    generate_structural_modifier_frames,
    generate_targeted_dependency_frames,
)
from trainmcq_pipeline.candidate_validation import validate_triple
from trainmcq_pipeline.graph_builder import (
    cached_nlp,
    deduplicate_triples,
    normalize_spacy_entity_label,
)
from trainmcq_pipeline.qa_graph_alignment import (
    _endpoint_values_match,
    _evidence_answer_span,
    _extractor_confidence,
    _normalized_answer_for_question,
    _ordered_compositional_paths,
    _question_support_focus_spans,
    _support_focus_span_present,
    infer_answer_type,
    infer_question_family,
    relation_compatible_with_question,
)
from trainmcq_pipeline.question_training_data import (
    _title_masked_relation_has_evidence_support,
    compositional_query_gate_reasons,
)
from trainmcq_pipeline.question_stem import validate_question_stem
from trainmcq_pipeline.question_plan import (
    _direct_question_blueprint,
    default_constraints,
    generator_input_from_plan,
)
from trainmcq_pipeline.mcq_validator import (
    options_semantically_equivalent,
    validate_distractor_candidate,
)
from trainmcq_pipeline.question_generator import validate_question_answer
from trainmcq_pipeline.item_planner import plan_graph_items
from trainmcq_pipeline.preprocess import (
    anchor_document_title_references,
    document_title_alias_statement,
)
from trainmcq_pipeline.pipeline_config import canonical_relation
from trainmcq_pipeline.semantic_validation import relation_evidence_support, relation_key


def validated_frames(sentence):
    doc = cached_nlp(sentence)
    frames = []
    for generator in (
        generate_single_pass_dependency_frames,
        generate_targeted_dependency_frames,
        generate_structural_modifier_frames,
    ):
        for frame in generator(doc):
            candidate = TripleCandidate(
                frame["subject"],
                frame["predicate"],
                frame["object"],
                frame["source"],
                frame["evidence"],
                frame["confidence"],
                dict(frame["features"]),
            )
            frames.append(validate_triple(candidate))
    return frames


class ExtractionRegressionTests(unittest.TestCase):
    @staticmethod
    def hard_stem_plan():
        return {
            "plan_id": "hard_plan",
            "difficulty_target": "HARD",
            "query_relation": "owned_by",
            "answer_text": "Vintage Books",
            "answer_type": "ORG",
            "anchor_text": "Erika Mitchell",
            "anchor_node_id": "erika",
            "answer_node_id": "vintage",
            "reasoning_edge_ids": ["writes_edge", "owned_edge"],
            "reasoning_path": [
                ["Erika Mitchell", "writes", "Fifty Shades"],
                ["Fifty Shades", "owned_by", "Vintage Books"],
            ],
            "evidence_sentences": [
                "Erika Mitchell wrote the Fifty Shades trilogy.",
                "Fifty Shades publishing rights were acquired by Vintage Books.",
            ],
        }

    def test_hard_stem_requires_both_relations_without_intermediate_leak(self):
        result = validate_question_stem({
            "question": (
                "Which publisher acquired the rights to the trilogy written by "
                "Erika Mitchell?"
            ),
            "domain": "Erika Mitchell",
        }, self.hard_stem_plan())
        self.assertTrue(result["valid"], result["reasons"])

    def test_hard_stem_rejects_intermediate_leakage(self):
        result = validate_question_stem({
            "question": (
                "Which publisher acquired the rights to Fifty Shades, written by "
                "Erika Mitchell?"
            ),
            "domain": "Erika Mitchell",
        }, self.hard_stem_plan())
        self.assertFalse(result["valid"])
        self.assertTrue(any(
            reason.startswith("hard_intermediate_leakage:")
            for reason in result["reasons"]
        ))

    def test_multihop_generator_input_masks_bridge_everywhere(self):
        alignment = {
            "answer": "Vintage Books",
            "answer_node_id": "vintage",
            "answer_node_name": "Vintage Books",
            "answer_type": "ORG",
            "answer_aliases": [],
            "anchor_node_id": "erika",
            "anchor_text": "Erika Mitchell",
            "supporting_path": [
                ["Erika Mitchell", "writes", "Fifty Shades"],
                ["Fifty Shades", "owned_by", "Vintage Books"],
            ],
            "supporting_evidence_sentences": [
                "Erika Mitchell wrote the Fifty Shades trilogy.",
                "Fifty Shades publishing rights were acquired by Vintage Books.",
            ],
            "evidence_sentence": (
                "Fifty Shades publishing rights were acquired by Vintage Books."
            ),
            "context_title": "Erika Mitchell, Fifty Shades",
        }
        generator_input = generator_input_from_plan({
            "question_type": "WHICH_ORGANIZATION",
            "difficulty": "HARD",
            "answer_type": "ORGANIZATION",
            "target_relation": "composed_path",
            "compositional_query": True,
            "reasoning_relations": ["writes", "owned_by"],
            "difficulty_proof": {
                "observed": {"supporting_fact_count": 2},
            },
            "constraints": default_constraints(),
        }, alignment)
        visible = "\n".join([
            generator_input["context_title"],
            *generator_input["masked_subgraph"],
            *generator_input["masked_evidence"],
        ])
        self.assertTrue(generator_input["masking_valid"])
        self.assertIn("[BRIDGE]", visible)
        self.assertNotIn("Fifty Shades", visible)
        self.assertGreater(generator_input["bridge_masked_occurrences"], 0)
        self.assertEqual("Erika Mitchell", generator_input["domain_hint"])
        self.assertEqual(
            "Which organization owns the work written by Erika Mitchell?",
            generator_input["question_blueprint"],
        )

    def test_person_alias_question_allows_natural_other_name_form(self):
        valid, reason = validate_question_answer({
            "question": (
                "By what other name is the person who directed Drunken Master II known?"
            ),
            "anchor": "Liu Chia-liang",
            "anchor_ner": "PERSON",
            "evidence": (
                "Drunken Master II was directed by Lau Kar-leung. "
                "Lau Kar-leung was also known as Liu Chia-liang."
            ),
            "predicate": "alias_of",
            "subject": "Lau Kar-leung",
            "object": "Liu Chia-liang",
        })
        self.assertTrue(valid, reason)

    def test_stem_output_rejects_options_from_question_model(self):
        result = validate_question_stem({
            "question": (
                "Which publisher acquired the rights to the trilogy written by "
                "Erika Mitchell?"
            ),
            "domain": "Erika Mitchell",
            "options": ["Vintage Books", "Other"],
        }, self.hard_stem_plan())
        self.assertFalse(result["valid"])
        self.assertTrue(any(
            reason.startswith("model_output_contains_prohibited_fields:")
            for reason in result["reasons"]
        ))

    def test_stem_output_rejects_placeholder_domain(self):
        result = validate_question_stem({
            "question": (
                "Which publisher acquired the rights to the trilogy written by "
                "Erika Mitchell?"
            ),
            "domain": "specific educational topic",
        }, self.hard_stem_plan())
        self.assertFalse(result["valid"])
        self.assertIn("domain_placeholder", result["reasons"])

    def test_stem_output_requires_exact_domain_hint(self):
        result = validate_question_stem({
            "question": (
                "Which publisher acquired the rights to the trilogy written by "
                "Erika Mitchell?"
            ),
            "domain": "publishing history",
        }, self.hard_stem_plan())
        self.assertFalse(result["valid"])
        self.assertIn("domain_hint_mismatch", result["reasons"])

    def test_plan_adapter_uses_clean_locked_anchor_and_full_evidence(self):
        plan = self.hard_stem_plan()
        plan["anchor_text"] = "Drunken Master II"
        edge = prepare_plan_edge(plan)
        self.assertEqual("Drunken Master II", edge["subject"])
        self.assertEqual("Drunken Master II", edge["locked_anchor"])
        self.assertEqual(2, len(edge["supporting_evidence_sentences"]))
        self.assertEqual(["writes", "owned_by"], edge["reasoning_relation_sequence"])

    def test_stem_batch_selection_balances_relations(self):
        plans = [
            {"plan_id": "a1", "difficulty_target": "EASY", "query_relation": "alias_of"},
            {"plan_id": "a2", "difficulty_target": "EASY", "query_relation": "alias_of"},
            {"plan_id": "b1", "difficulty_target": "EASY", "query_relation": "born_in"},
            {"plan_id": "h1", "difficulty_target": "HARD", "query_relation": "owned_by"},
        ]
        selected = select_balanced_plans(
            plans,
            {"HARD": None, "EASY": 2},
            max_per_relation=1,
        )
        self.assertEqual(["h1", "a1", "b1"], [row["plan_id"] for row in selected])

    def test_plan_pool_rehydrates_fact_and_literal_edges(self):
        graph = graph_from_payload({
            "nodes": [
                {"id": "a", "name": "Alpha", "type": "CONCEPT", "aliases": ["Alpha"], "graph_level": "entity"},
                {"id": "b", "name": "Beta", "type": "CONCEPT", "aliases": ["Beta"], "graph_level": "entity"},
            ],
            "edges": [
                {"source": "a", "target": "b", "key": "related_to", "predicate": "related_to", "edge_role": "fact_relation"},
                {"source": "a", "target": "", "key": "event_date", "predicate": "event_date", "edge_role": "literal"},
            ],
        }, {"context_id": "ctx", "source": "squad"})
        self.assertTrue(graph.has_edge("a", "b", key="related_to"))
        self.assertEqual(1, len(graph.graph["literal_edges"]))
        self.assertEqual("ctx", graph.graph["context_id"])

    def test_plan_answer_uniqueness_follows_full_relation_sequence(self):
        graph = graph_from_payload({
            "nodes": [
                {"id": "work", "name": "Work", "type": "WORK_OF_ART"},
                {"id": "author_a", "name": "Author A", "type": "PERSON"},
                {"id": "author_b", "name": "Author B", "type": "PERSON"},
                {"id": "alias_a", "name": "Alias A", "type": "PERSON"},
            ],
            "edges": [
                {
                    "source": "work", "target": "author_a", "key": "written_by",
                    "predicate": "written_by", "canonical_relation": "written_by",
                    "edge_role": "fact_relation", "graph_support_eligible": True,
                },
                {
                    "source": "work", "target": "author_b", "key": "written_by_2",
                    "predicate": "written_by", "canonical_relation": "written_by",
                    "edge_role": "fact_relation", "graph_support_eligible": True,
                },
                {
                    "source": "author_a", "target": "alias_a", "key": "alias_of",
                    "predicate": "alias_of", "canonical_relation": "alias_of",
                    "edge_role": "fact_relation", "graph_support_eligible": True,
                },
            ],
        })
        self.assertEqual(
            {"author_a", "author_b"},
            _reachable_answer_nodes(graph, "work", ["written_by"]),
        )
        self.assertEqual(
            {"alias_a"},
            _reachable_answer_nodes(graph, "work", ["written_by", "alias_of"]),
        )

    def test_direct_evidence_rejects_coordinated_answers(self):
        reason = _direct_evidence_ambiguity_reason({
            "predicate": "written_by",
            "object": "Elizabeth Longford",
            "evidence": (
                "The biographies written by Elizabeth Longford and "
                "Cecil Woodham-Smith are still widely admired."
            ),
        })
        self.assertEqual("coordinated_answers_in_evidence", reason)
        self.assertEqual("", _direct_evidence_ambiguity_reason({
            "predicate": "directed_by",
            "object": "Mélanie Laurent",
            "evidence": (
                "Galveston was directed by Mélanie Laurent and written by "
                "Nic Pizzolatto."
            ),
        }))

    def test_plan_contract_rejects_deictic_anchor_and_generic_person(self):
        plan = {
            "difficulty_target": "EASY",
            "answer_node_id": "answer",
            "answer_text": "Census data",
            "answer_type": "CONCEPT",
            "anchor_node_id": "anchor",
            "anchor_text": "others",
            "query_relation": "condition_for",
            "reasoning_edge_ids": ["edge"],
            "reasoning_path": [["others", "condition_for", "Census data"]],
            "evidence_sentences": ["Others depended on Census data."],
            "evidence_ids": ["e1"],
            "document_ids": ["d1"],
            "difficulty_proof": {"fact_count": 1},
        }
        self.assertEqual("anchor_not_specific", _plan_contract_reason(plan))
        plan["anchor_text"] = "Kobylańska Catalogue"
        plan["answer_text"] = "the Polish musicologist"
        plan["answer_type"] = "PERSON"
        self.assertEqual("answer_not_specific", _plan_contract_reason(plan))

    def test_plan_anchor_specificity_rejects_generic_short_phrases(self):
        for value in (
            "others",
            "a product",
            "federal assistance",
            "Subsequent annexation",
            "The current I",
            "the base of the peak, below the glaciated area",
        ):
            self.assertFalse(_specific_plan_anchor(value), value)
        for value in (
            "Gunpowder",
            "Erika Mitchell",
            "the Creative Commons licenses",
            "the base of the named Alpine peak below the glaciated area",
        ):
            self.assertTrue(_specific_plan_anchor(value), value)

    def test_active_agent_is_not_valid_used_in_subject(self):
        supported, reason, _ = relation_evidence_support({
            "subject": "The Catholic Church",
            "subject_type": "ORG",
            "predicate": "used_in",
            "object": "the celebration",
            "object_type": "EVENT",
            "evidence": "The Catholic Church uses wine in the celebration of the Eucharist.",
        })
        self.assertFalse(supported)
        self.assertEqual("used_in_argument_not_supported", reason)

    def test_easy_relation_blueprint_preserves_direction(self):
        self.assertEqual(
            "What are the Creative Commons licenses used for?",
            _direct_question_blueprint(
                "the Creative Commons licenses", "CONCEPT", "used_for"
            ),
        )
        self.assertEqual(
            "Which organization developed SES?",
            _direct_question_blueprint("SES", "ORGANIZATION", "developed_by"),
        )

    def test_hard_plan_rejects_unregistered_support_hop(self):
        graph = graph_from_payload({
            "nodes": [
                {"id": "a", "name": "Alpha", "type": "PERSON", "aliases": ["Alpha"], "graph_level": "entity"},
                {"id": "b", "name": "Beta", "type": "WORK_OF_ART", "aliases": ["Beta"], "graph_level": "entity"},
                {"id": "c", "name": "Gamma", "type": "PERSON", "aliases": ["Gamma"], "graph_level": "entity"},
            ],
            "edges": [
                {
                    "source": "a", "target": "b", "key": "link_through",
                    "predicate": "link_through", "edge_role": "fact_relation",
                    "graph_support_eligible": True, "mcq_target_eligible": False,
                    "relation_registered": False, "evidence": ["Alpha links to Beta."],
                    "evidence_ids": ["e1"], "document_ids": ["d1"],
                },
                {
                    "source": "b", "target": "c", "key": "written_by",
                    "predicate": "written_by", "edge_role": "fact_relation",
                    "graph_support_eligible": True, "mcq_target_eligible": True,
                    "relation_registered": True, "evidence": ["Beta was written by Gamma."],
                    "evidence_ids": ["e2"], "document_ids": ["d1"],
                },
            ],
        }, {"context_id": "ctx", "source": "squad"})
        planning = plan_graph_items(graph, [], requested_difficulty="HARD")
        self.assertFalse(planning.items)
        self.assertTrue(any(
            item.get("reason") == "hard_requires_registered_relations"
            for item in planning.rejected
        ))

    def test_hard_plan_requires_specific_intermediate(self):
        self.assertFalse(_specific_hard_endpoint("the common name", "CONCEPT"))
        self.assertTrue(_specific_hard_endpoint("Fifty Shades", "WORK_OF_ART"))

    def test_known_as_recovers_exact_alias_endpoint(self):
        frames = validated_frames(
            "The 2017-18 EFL Cup is known as the Carabao Cup due to sponsorship."
        )
        self.assertTrue(any(
            frame.valid
            and frame.source == "spacy_named_alias_frame"
            and frame.subject_text == "The 2017-18 EFL Cup"
            and frame.object_text == "the Carabao Cup"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "alias_of"
            for frame in frames
        ))
        self.assertTrue(relation_compatible_with_question(
            "alias_of",
            "The cup has what nickname?",
            "answer_is_object",
            observed_predicate="known as",
        ))

    def test_preposed_date_recovers_passive_event_date(self):
        frames = validated_frames(
            "On 15 December 1840, a state funeral was held."
        )
        self.assertTrue(any(
            frame.valid
            and frame.source == "spacy_event_date_frame"
            and frame.subject_text == "a state funeral"
            and frame.object_text == "15 December 1840"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "event_date"
            for frame in frames
        ))

    def test_possessive_capital_recovers_owner_and_location(self):
        frames = validated_frames(
            "The Sultanate of Ifat, led by the Walashma dynasty with The Sultanate "
            "of Ifat's capital at Zeila, ruled over parts of eastern Ethiopia."
        )
        self.assertTrue(any(
            frame.valid
            and frame.source == "spacy_capital_frame"
            and frame.subject_text == "The Sultanate of Ifat"
            and frame.object_text == "Zeila"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "has_capital"
            for frame in frames
        ))

    def test_registered_has_relation_survives_deduplication(self):
        triples = deduplicate_triples([{
            "subject": "The Sultanate of Ifat",
            "predicate": "has_capital",
            "canonical_relation": "has_capital",
            "open_relation": False,
            "observed_predicate": "capital_at",
            "object": "Zeila",
            "evidence": "The Sultanate of Ifat's capital at Zeila.",
        }])
        self.assertEqual("has_capital", triples[0]["predicate"])

    def test_passive_event_location_recovers_venue(self):
        frames = validated_frames(
            "The 2017-18 EFL Cup will be held at Wembley Stadium in London."
        )
        self.assertTrue(any(
            frame.valid
            and frame.source == "spacy_event_location_frame"
            and frame.subject_text == "The 2017-18 EFL Cup"
            and frame.object_text == "Wembley Stadium"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "event_location"
            for frame in frames
        ))

    def test_relation_grounding_is_extractor_confidence(self):
        self.assertEqual(0.95, _extractor_confidence({
            "confidence": 0.95,
            "score": 0.56,
            "questionability_score": 0.66,
            "relation_grounding": {"confidence": 0.95},
        }))

    def test_unique_resolved_evidence_keeps_explicit_subject(self):
        original = "It is known as the Carabao Cup."
        resolved = "The EFL Cup is known as the Carabao Cup."
        metadata = _evidence_answer_span(
            {
                "subject": "The EFL Cup",
                "object": "the Carabao Cup",
                "evidence": [resolved],
                "evidence_records": [{"text": original, "resolved_text": resolved}],
            },
            "Carabao Cup",
            original.index("Carabao Cup"),
            original,
        )
        self.assertEqual("evidence_text_match", metadata["method"])
        self.assertEqual(resolved, metadata["evidence_text"])

    def test_hotpot_support_focus_tracks_named_venue(self):
        spans = _question_support_focus_spans(
            "Manchester United will enter the cup whose final is held at "
            "Wembley Stadium in London?"
        )
        self.assertIn("Manchester United", spans)
        self.assertIn("Wembley Stadium", spans)
        self.assertIn("London", spans)
        self.assertFalse(_support_focus_span_present(
            "Wembley Stadium",
            ["Manchester United participates in the EFL Cup."],
        ))
        self.assertTrue(_support_focus_span_present(
            "Wembley Stadium",
            ["The EFL Cup will be held at Wembley Stadium in London."],
        ))

    def test_marriage_keeps_full_person_name(self):
        frames = validated_frames(
            "Eleven days after Albert's death, Victoria's eldest daughter "
            "married Prince Frederick William of Prussia in London."
        )
        matches = [
            frame for frame in frames
            if frame.valid
            and frame.object_text == "Prince Frederick William of Prussia"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "spouse_of"
        ]
        self.assertTrue(matches)

    def test_role_apposition_becomes_leadership_edge(self):
        frames = validated_frames(
            "In response to this, the head of the Academy of Sciences of Moldova, "
            "Ion Bărbuţă, described the dictionary as politically motivated."
        )
        matches = [
            frame for frame in frames
            if frame.valid
            and frame.source == "spacy_role_apposition"
            and "Academy of Sciences of Moldova" in frame.subject_text
            and frame.object_text == "Ion Bărbuţă"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "led_by"
        ]
        self.assertTrue(matches)

    def test_passive_acquisition_uses_local_subject(self):
        frames = validated_frames(
            "Originally self-published as an ebook and a print-on-demand, publishing "
            "rights were acquired by Vintage Books in March 2012."
        )
        matches = [
            frame for frame in frames
            if frame.valid
            and frame.source == "spacy_passive_agent"
            and frame.object_text == "Vintage Books"
            and frame.subject_text.endswith("rights")
            and "," not in frame.subject_text
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "owned_by"
        ]
        self.assertTrue(matches)

    def test_recording_date_targets_work_not_band(self):
        frames = validated_frames(
            "Live at Bestival 2012 is a live album by New Order, recorded in "
            "September 2012 at Bestival 2012."
        )
        work_matches = [
            frame for frame in frames
            if frame.valid
            and frame.subject_text == "Live at Bestival 2012"
            and frame.object_text == "September 2012"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "recorded_in"
        ]
        band_matches = [
            frame for frame in frames
            if frame.valid
            and frame.subject_text == "New Order"
            and frame.object_text == "September 2012"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "recorded_in"
        ]
        self.assertTrue(work_matches)
        self.assertFalse(band_matches)

    def test_how_many_clause_answer_is_trimmed_to_quantity(self):
        answer, reasons = _normalized_answer_for_question(
            "More than 44,000 lost their lives",
            "How many Canadians lost their lives?",
            "More than 44,000 lost their lives and 54,000 were wounded.",
            0,
        )
        self.assertEqual("More than 44,000", answer)
        self.assertEqual(["trim_repeated_how_many_predicate_from_answer"], reasons)

    def test_transitive_stars_uses_work_to_person_direction(self):
        frames = validated_frames(
            "Galveston stars Elle Fanning, Lili Reinhart and Ben Foster."
        )
        self.assertTrue(any(
            frame.valid
            and frame.subject_text == "Galveston"
            and frame.object_text == "Lili Reinhart"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "features"
            for frame in frames
        ))

    def test_album_artist_connects_work_to_band(self):
        frames = validated_frames(
            "Live at Bestival 2012 is a live album by New Order, recorded in "
            "September 2012 at Bestival 2012."
        )
        self.assertTrue(any(
            frame.valid
            and frame.subject_text == "Live at Bestival 2012"
            and frame.object_text == "New Order"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "recorded_by"
            for frame in frames
        ))

    def test_hall_membership_parenthetical_recovers_induction_year(self):
        frames = validated_frames(
            "A member of both the College Football (1986) and Pro Football Hall "
            "of Fame (1988), Michael Keller Ditka was the 1961 UPI NFL Rookie of Year."
        )
        self.assertTrue(any(
            frame.valid
            and frame.subject_text == "Michael Keller Ditka"
            and frame.object_text == "1988"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "inducted_in"
            for frame in frames
        ))

    def test_document_title_anchors_generic_page_subjects(self):
        resolved, replacements = anchor_document_title_references(
            "The character was voiced by Mel Blanc.",
            "The character was voiced by Mel Blanc.",
            "Frito Bandito",
            "The Frito Bandito was the cartoon mascot for Fritos corn chips.",
        )
        self.assertEqual("Frito Bandito was voiced by Mel Blanc.", resolved)
        self.assertEqual("document_title_anchor", replacements[0]["source"])

        resolved, replacements = anchor_document_title_references(
            "The final will be held at Wembley Stadium in London.",
            "The final will be held at Wembley Stadium in London.",
            "2017-18 EFL Cup",
            "The 2017-18 EFL Cup is the 58th season of the EFL Cup.",
        )
        self.assertEqual(
            "2017-18 EFL Cup will be held at Wembley Stadium in London.",
            resolved,
        )
        self.assertEqual("document_title_anchor", replacements[0]["source"])

        resolved, replacements = anchor_document_title_references(
            "Originally self-published, publishing rights were acquired by Vintage Books.",
            "Originally self-published, publishing rights were acquired by Vintage Books.",
            "Fifty Shades of Grey",
            "Fifty Shades of Grey is a 2011 erotic romance novel by British author E. L. James.",
        )
        self.assertIn("Fifty Shades of Grey publishing rights", resolved)
        self.assertEqual("document_title_anchor", replacements[0]["source"])

    def test_title_rights_frame_uses_exact_work(self):
        frames = validated_frames(
            "Originally self-published, Fifty Shades of Grey publishing rights "
            "were acquired by Vintage Books in March 2012."
        )
        self.assertTrue(any(
            frame.valid
            and frame.subject_text == "Fifty Shades of Grey"
            and frame.object_text == "Vintage Books"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "owned_by"
            for frame in frames
        ))

    def test_biography_title_creates_alias_statement(self):
        statement = document_title_alias_statement(
            "Mike Ditka",
            "Michael Keller Ditka (born Michael Dyczko) is a former football coach.",
        )
        self.assertEqual(
            "Michael Keller Ditka is also known as Mike Ditka.",
            statement,
        )

    def test_performance_frame_uses_person_not_career(self):
        frames = validated_frames(
            "Melvin Jerome \"Mel\" Blanc began Melvin Jerome \"Mel\" Blanc's "
            "60-plus-year career performing in radio."
        )
        valid_performance = [
            frame for frame in frames
            if frame.valid
            and frame.object_text == "radio"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "performs_in"
        ]
        self.assertTrue(any("Blanc" in frame.subject_text for frame in valid_performance))
        self.assertFalse(any(frame.subject_text.endswith("career") for frame in valid_performance))

    def test_embedded_question_uses_terminal_answer_slot(self):
        question = (
            "The Frito Bandito was voiced by an actor who began his career "
            "performing in what?"
        )
        self.assertEqual("WHAT", infer_question_family(question))

    def test_who_question_preserves_exact_organization_type(self):
        metadata = infer_answer_type(
            "Vintage Books",
            matched_node_type="ORG",
            question="Who acquired the publishing rights?",
            evidence="The publishing rights were acquired by Vintage Books.",
        )
        self.assertEqual("ORGANIZATION", metadata["final_answer_type"])
        self.assertEqual("matched_graph_node", metadata["answer_type_source"])

    def test_rights_phrase_is_not_a_cardinal(self):
        self.assertEqual(
            "CONCEPT",
            normalize_spacy_entity_label(
                "Fifty Shades of Grey publishing rights",
                "CARDINAL",
                "Fifty Shades of Grey publishing rights were acquired by Vintage Books.",
            ),
        )

    def test_portrayal_frame_keeps_character_object(self):
        frames = validated_frames(
            'Lili Pauline Reinhart is known for portraying Betty Cooper on '
            'The CW television series "Riverdale.'
        )
        self.assertTrue(any(
            frame.valid
            and frame.subject_text == "Lili Pauline Reinhart"
            and frame.object_text == "Betty Cooper"
            and relation_key(frame.predicate_text, frame.object_text, frame.evidence) == "portrays"
            for frame in frames
        ))

    def test_person_name_variant_connects_supporting_paths(self):
        self.assertTrue(
            _endpoint_values_match("Lili Pauline Reinhart", "Lili Reinhart")
        )

    def test_edge_evidence_wins_over_unrelated_earlier_answer_occurrence(self):
        first = 'Mel Blanc was an American radio comedian.'
        grounded = 'Mel Blanc began his career performing in radio.'
        context = f"{first} {grounded}"
        metadata = _evidence_answer_span(
            {"evidence": [grounded]},
            "radio",
            context.index("radio"),
            context,
        )
        self.assertEqual("evidence_text_match", metadata["method"])
        self.assertEqual(grounded, metadata["evidence_text"])

    def test_answer_name_alias_keeps_relation_grounded_evidence(self):
        grounded = (
            'Lili Pauline Reinhart is known for portraying Betty Cooper on '
            'The CW television series "Riverdale.'
        )
        metadata = _evidence_answer_span(
            {
                "subject": "Lili Pauline Reinhart",
                "object": "Betty Cooper",
                "evidence": [grounded],
            },
            "Lili Reinhart",
            0,
            "Lili Reinhart. " + grounded,
        )
        self.assertEqual("evidence_alias_match", metadata["method"])
        self.assertEqual(grounded, metadata["evidence_text"])

    def test_intersection_paths_are_compositional(self):
        paths = _ordered_compositional_paths(
            [
                ["Lili Pauline Reinhart", "portrays", "Betty Cooper"],
                ["Galveston", "features", "Lili Reinhart"],
            ],
            "Lili Reinhart",
        )
        self.assertEqual(2, len(paths))
        self.assertEqual("features", paths[0][1])
        self.assertEqual("portrays", paths[1][1])

        alignment = {
            "answer": "Lili Reinhart",
            "answer_aliases": ["Lili Pauline Reinhart"],
            "anchor_text": "Galveston",
            "supporting_path": paths,
            "supporting_edge_ids": ["features_edge", "portrays_edge"],
            "supporting_subgraph_connected": True,
            "supporting_provenance_complete": True,
            "reasoning_relations": ["features", "portrays"],
            "target_question": (
                "Which actress in Galveston portrays Betty Cooper in Riverdale?"
            ),
            "compositional_query": True,
            "target_relation": "composed_path",
            "evidence_sentence": (
                "Galveston stars Elle Fanning, Lili Reinhart and Ben Foster."
            ),
            "supporting_evidence_sentences": [
                "Lili Pauline Reinhart portrays Betty Cooper in Riverdale."
            ],
        }
        self.assertEqual([], compositional_query_gate_reasons(alignment))
        self.assertTrue(_title_masked_relation_has_evidence_support(alignment))

        sft_row = {
            "target_relation": "composed_path",
            "compositional_query": True,
            "reasoning_relations": ["features", "portrays"],
            "validator_metadata": {
                "relation_source": "graph_path_composition",
                "relation_provenance": "evidence_only",
                "supporting_edge_count": 2,
                "supporting_provenance_complete": True,
                "question_plan_valid": True,
                "provenance": {
                    "final": {"supporting_subgraph_connected": True},
                },
            },
        }
        self.assertTrue(
            _verified_compositional_target(sft_row, canonical_relation)
        )

    def test_passed_stem_is_adapted_without_generating_options(self):
        stem = {
            "question": "Who directed Film X?",
            "domain": "Film X",
            "answer_text": "Ada Lovelace",
            "answer_type": "PERSON",
            "anchor_text": "Film X",
            "query_relation": "directed_by",
            "difficulty_target": "EASY",
            "reasoning_path": [["Film X", "directed_by", "Ada Lovelace"]],
            "reasoning_edge_ids": ["edge_1"],
            "evidence_sentences": ["Film X was directed by Ada Lovelace."],
            "evidence_ids": ["evidence_1"],
            "document_ids": ["document_1"],
            "document_titles": ["Film X"],
            "stem_contract": "question_plus_domain_only_v1",
        }
        question_data = stem_to_question_data(stem)
        self.assertEqual("Ada Lovelace", question_data["anchor"])
        self.assertEqual("directed_by", question_data["predicate"])
        self.assertEqual("PERSON", question_data["anchor_fine_type"])
        self.assertNotIn("options", question_data)
        self.assertTrue(question_data["question_plan"]["plan_valid"])

    def test_post_stem_stage_rejects_prebuilt_options(self):
        self.assertEqual(
            "stem_already_contains_options",
            stem_input_contract_reason({
                "question": "Who directed Film X?",
                "answer_text": "Ada Lovelace",
                "reasoning_path": [["Film X", "directed_by", "Ada Lovelace"]],
                "options_generated": True,
            }),
        )

    def test_schema_location_type_survives_stem_adapter(self):
        stem = {
            "question": "What is the capital of the Sultanate of Ifat?",
            "answer_text": "Zeila",
            "answer_type": "LOCATION",
            "anchor_text": "the Sultanate of Ifat",
            "query_relation": "has_capital",
            "difficulty_target": "EASY",
            "reasoning_path": [["the Sultanate of Ifat", "has_capital", "Zeila"]],
            "reasoning_edge_ids": ["edge_1"],
            "evidence_sentences": ["The capital of the Sultanate of Ifat was Zeila."],
            "document_ids": ["document_1"],
        }
        question_data = stem_to_question_data(stem)
        self.assertEqual("LOCATION", question_data["anchor_fine_type"])

    def test_plural_award_answer_gets_award_subtype(self):
        stem = {
            "question": "What does the career include?",
            "answer_text": "six Filmfare Awards",
            "answer_type": "CONCEPT",
            "anchor_text": "the career",
            "query_relation": "has_part",
            "difficulty_target": "EASY",
            "reasoning_path": [["the career", "has_part", "six Filmfare Awards"]],
            "reasoning_edge_ids": ["edge_1"],
            "evidence_sentences": ["The career includes six Filmfare Awards."],
            "document_ids": ["document_1"],
        }
        self.assertEqual("AWARD", stem_to_question_data(stem)["anchor_fine_type"])

    def test_corpus_catalog_node_is_graph_grounded_but_not_an_answer(self):
        stem = {
            "question": "Who directed Film X?",
            "answer_text": "Ada Lovelace",
            "answer_type": "PERSON",
            "anchor_text": "Film X",
            "query_relation": "directed_by",
            "difficulty_target": "EASY",
            "reasoning_path": [["Film X", "directed_by", "Ada Lovelace"]],
            "reasoning_edge_ids": ["edge_1"],
            "evidence_sentences": ["Film X was directed by Ada Lovelace."],
            "evidence_ids": ["evidence_1"],
            "document_ids": ["document_1"],
        }
        graph = graph_from_payload({
            "nodes": [
                {"id": "film_x", "name": "Film X", "type": "WORK_OF_ART"},
                {"id": "ada", "name": "Ada Lovelace", "type": "PERSON"},
            ],
            "edges": [{
                "source": "film_x",
                "target": "ada",
                "key": "directed_by",
                "subject": "Film X",
                "predicate": "directed_by",
                "object": "Ada Lovelace",
                "edge_role": "fact_relation",
            }],
        })
        catalog = build_corpus_node_catalog([{
            "context_id": "other_context",
            "source": "hotpotqa",
            "graph": {"nodes": [{
                "id": "grace",
                "name": "Grace Hopper",
                "type": "PERSON",
                "aliases": ["Grace Hopper"],
            }]},
        }])
        question_data = stem_to_question_data(stem)
        added = augment_graph_with_catalog(
            graph,
            catalog,
            question_data,
            context_id="current_context",
        )
        self.assertEqual(["Grace Hopper"], [row["name"] for row in added])
        validation = validate_distractor_candidate(
            question_data,
            {"text": "Grace Hopper", "source": "context_graph"},
            graph,
        )
        self.assertTrue(validation["valid"])
        self.assertEqual("relation_not_satisfied", validation["failure_reason"])

    def test_isolated_catalog_node_cannot_pass_hard_near_miss_gate(self):
        stem = {
            "question": "Who directed the work written by Writer One?",
            "answer_text": "Ada Lovelace",
            "answer_type": "PERSON",
            "anchor_text": "Writer One",
            "query_relation": "directed_by",
            "difficulty_target": "HARD",
            "dataset_source": "hotpotqa",
            "reasoning_path": [
                ["Writer One", "written_by", "Film X"],
                ["Film X", "directed_by", "Ada Lovelace"],
            ],
            "reasoning_edge_ids": ["edge_1", "edge_2"],
            "evidence_sentences": [
                "Writer One wrote Film X.",
                "Film X was directed by Ada Lovelace.",
            ],
            "document_ids": ["document_1", "document_2"],
        }
        graph = graph_from_payload({
            "nodes": [
                {"id": "writer", "name": "Writer One", "type": "PERSON"},
                {"id": "film", "name": "Film X", "type": "WORK_OF_ART"},
                {"id": "ada", "name": "Ada Lovelace", "type": "PERSON"},
            ],
            "edges": [
                {"source": "writer", "target": "film", "key": "written_by", "subject": "Writer One", "predicate": "written_by", "object": "Film X"},
                {"source": "film", "target": "ada", "key": "directed_by", "subject": "Film X", "predicate": "directed_by", "object": "Ada Lovelace"},
            ],
        })
        question_data = stem_to_question_data(stem)
        graph.add_node(
            "catalog__person__grace",
            name="Grace Hopper",
            type="PERSON",
            aliases=["Grace Hopper"],
            graph_level="corpus_catalog",
        )
        validation = validate_distractor_candidate(
            question_data,
            {"text": "Grace Hopper", "source": "context_graph"},
            graph,
        )
        self.assertFalse(validation["valid"])
        self.assertIn("distractor_not_near_miss", validation["reasons"])

    def test_answer_alias_cannot_be_used_as_distractor(self):
        graph = graph_from_payload({
            "nodes": [
                {"id": "lau", "name": "Lau Kar-leung", "type": "PERSON"},
                {"id": "liu", "name": "Liu Chia-liang", "type": "PERSON"},
                {"id": "film", "name": "Drunken Master II", "type": "WORK_OF_ART"},
            ],
            "edges": [
                {"source": "film", "target": "lau", "key": "directed_by", "subject": "Drunken Master II", "predicate": "directed_by", "object": "Lau Kar-leung"},
                {"source": "lau", "target": "liu", "key": "alias_of", "subject": "Lau Kar-leung", "predicate": "alias_of", "object": "Liu Chia-liang"},
            ],
        })
        self.assertTrue(
            options_semantically_equivalent(graph, "Lau Kar-leung", "Liu Chia-liang")
        )
        validation = validate_distractor_candidate(
            {
                "anchor": "Liu Chia-liang",
                "anchor_ner": "PERSON",
                "anchor_fine_type": "PERSON",
                "requested_difficulty": "HARD",
                "supporting_path": [
                    ["Drunken Master II", "directed_by", "Lau Kar-leung"],
                    ["Lau Kar-leung", "alias_of", "Liu Chia-liang"],
                ],
            },
            {"text": "Lau Kar-leung", "source": "context_graph"},
            graph,
        )
        self.assertFalse(validation["valid"])
        self.assertIn("distractor_alias_of_answer", validation["reasons"])

    def test_relation_peer_is_preferred_over_generic_same_type_node(self):
        graph = graph_from_payload({
            "nodes": [
                {"id": "answer", "name": "Ada Lovelace", "type": "PERSON"},
                {"id": "generic", "name": "Grace Hopper", "type": "PERSON"},
                {"id": "peer", "name": "Kathryn Bigelow", "type": "PERSON"},
            ],
        })
        selected = _select_semantically_distinct(
            {"anchor": "Ada Lovelace", "requested_difficulty": "EASY"},
            [
                {"text": "Grace Hopper", "source": "context_graph", "final_score": 0.9, "graph_validation": {}},
                {"text": "Kathryn Bigelow", "source": "corpus_relation_peer", "final_score": 0.5, "catalog_relation_peer": True, "graph_validation": {}},
            ],
            graph,
            count=1,
        )
        self.assertEqual("Kathryn Bigelow", selected[0]["text"])

    def test_publisher_distractor_requires_publisher_like_organization(self):
        graph = graph_from_payload({
            "nodes": [
                {"id": "magazine", "name": "Country Living", "type": "PUBLICATION"},
                {"id": "hearst", "name": "Hearst Corporation", "type": "ORGANIZATION"},
                {"id": "nypd", "name": "NYPD", "type": "ORGANIZATION"},
            ],
            "edges": [{
                "source": "magazine",
                "target": "hearst",
                "key": "published_by",
                "subject": "Country Living",
                "predicate": "published_by",
                "object": "Hearst Corporation",
            }],
        })
        accepted, rejected = _validated_candidates(
            {
                "anchor": "Hearst Corporation",
                "anchor_ner": "ORGANIZATION",
                "anchor_fine_type": "ORG",
                "predicate": "published_by",
                "requested_difficulty": "EASY",
                "supporting_path": [["Country Living", "published_by", "Hearst Corporation"]],
            },
            [{"text": "NYPD", "source": "context_graph", "answer_similarity": 0.5}],
            graph,
        )
        self.assertEqual([], accepted)
        self.assertIn(
            "publisher_distractor_not_plausible",
            rejected[0]["graph_validation"]["reasons"],
        )


if __name__ == "__main__":
    unittest.main()
