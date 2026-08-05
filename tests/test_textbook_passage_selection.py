from __future__ import annotations

import unittest

from trainmcq_pipeline.textbook_passage_selection import (
    PassageCandidate,
    PassageSelectionConfig,
    TextPage,
    passage_to_context,
    score_passage,
    select_passages,
    strip_visual_blocks,
)


class TextbookPassageSelectionTests(unittest.TestCase):
    def test_prefers_graphable_instructional_passages_over_exercises(self) -> None:
        pages = [
            TextPage(
                page_number=1,
                title="Review",
                text=(
                    "Review Questions. What is photosynthesis? Which answer is correct? "
                    "Multiple choice exercises ask students to choose the best answer. "
                    "What should you remember from the chapter? Explain your answer."
                ),
            ),
            TextPage(
                page_number=2,
                title="Photosynthesis",
                text=(
                    "Photosynthesis is a process used by plants, algae, and some bacteria "
                    "to convert light energy into chemical energy. Chlorophyll is the pigment "
                    "that absorbs light in chloroplasts. The process produces glucose and oxygen, "
                    "and it includes light-dependent reactions and the Calvin cycle."
                ),
            ),
            TextPage(
                page_number=3,
                title="Cellular Respiration",
                text=(
                    "Cellular respiration is the process that releases energy from glucose. "
                    "Glycolysis occurs in the cytoplasm, whereas the citric acid cycle occurs "
                    "in mitochondria. Because oxygen accepts electrons at the end of the electron "
                    "transport chain, aerobic respiration produces more ATP than fermentation."
                ),
            ),
        ]
        config = PassageSelectionConfig(
            max_passages=2,
            min_chars=120,
            target_chars=260,
            max_chars=520,
            max_per_page=1,
            min_score=0.25,
        )

        selected, scored, summary = select_passages(pages, config)

        self.assertEqual(summary["selected_count"], 2)
        self.assertGreaterEqual(summary["candidate_count"], 3)
        selected_pages = {item.candidate.page_start for item in selected}
        self.assertEqual(selected_pages, {2, 3})
        exercise = next(item for item in scored if item.candidate.page_start == 1)
        self.assertIn("assessment_or_exercise", exercise.reasons)

    def test_exports_selected_passage_as_graph_context(self) -> None:
        pages = [
            TextPage(
                page_number=5,
                title="Matter",
                text=(
                    "An atom is the smallest unit of an element that retains the properties "
                    "of that element. Atoms contain protons, neutrons, and electrons. "
                    "Because protons carry positive charge, the number of protons determines "
                    "the atomic number of an element."
                ),
            )
        ]
        config = PassageSelectionConfig(
            max_passages=1,
            min_chars=80,
            target_chars=220,
            max_chars=420,
            min_score=0.2,
        )
        selected, _scored, _summary = select_passages(pages, config)

        context = passage_to_context(
            selected[0],
            text_id=0,
            book_title="Science 101",
            source_id="science_101",
        )

        self.assertEqual(context["source"], "textbook")
        self.assertEqual(context["qa_count"], 0)
        self.assertEqual(context["qas"], [])
        self.assertIn("selector_score", context["textbook_metadata"])
        self.assertIn("Science 101", context["title"])

    def test_text_without_page_breaks_does_not_apply_page_quota(self) -> None:
        pages = [
            TextPage(
                page_number=None,
                title="No Page Breaks",
                text=" ".join(
                    [
                        "Photosynthesis is a process that converts light energy into chemical energy. Chlorophyll absorbs light and produces glucose.",
                        "Respiration is a process that releases energy from glucose. Oxygen accepts electrons and produces more ATP.",
                        "Evaporation is the process by which liquid water becomes water vapor. Temperature affects the rate of evaporation.",
                    ]
                ),
            )
        ]
        config = PassageSelectionConfig(
            max_passages=3,
            min_chars=80,
            target_chars=150,
            max_chars=260,
            max_per_page=1,
            min_score=0.2,
        )

        selected, _scored, _summary = select_passages(pages, config)

        self.assertGreaterEqual(len(selected), 2)
        self.assertTrue(all(item.candidate.page_start is None for item in selected))

    def test_reference_and_editorial_artifacts_are_penalized(self) -> None:
        reference = PassageCandidate(
            text=(
                "[12]. Guo, S., Liao, L., Li, C., & Chua, T. S. (2024). "
                "A survey on neural question generation: Methods, applications, and prospects. "
                "arXiv preprint arXiv:2402.18267. Proceedings of the International Conference on AI-Driven Smart Systems. "
                "Authorized licensed use limited to a research center. Downloaded on June 12, 2026 from IEEE Xplore."
            ),
            source_order=0,
            page_start=6,
            title="References",
        )
        editorial = PassageCandidate(
            text=(
                "Answer-aware prompts reduce hallucinations by grounding generated questions in selected concepts. "
                "Expand the caption of Figure 1 to include a detailed mapping of preprocessing, embedding, generation, "
                "graph-based distractor selection, and filtering. The model uses semantic embeddings to control content quality."
            ),
            source_order=1,
            page_start=2,
            title="Framework",
        )

        reference_score = score_passage(reference)
        editorial_score = score_passage(editorial)

        self.assertIn("bibliography_like", reference_score.reasons)
        self.assertIn("publisher_or_license_footer", reference_score.reasons)
        self.assertLess(reference_score.score, 0.28)
        self.assertIn("editorial_instruction_artifact", editorial_score.reasons)
        self.assertLess(editorial_score.score, 0.5)

    def test_visual_captions_are_removed_before_selection(self) -> None:
        text = (
            "Fig.1: MCQ Framework Figure 1 illustrates the end-to-end workflow of the proposed framework. "
            "Semantic embeddings created using SBERT embed sentences and candidate answers into a dense vector space. "
            "The local knowledge graph links entities through semantic relationships and supports graph-guided "
            "distractor selection. Answer-aware prompts reduce hallucinations because generated questions are "
            "grounded in selected concepts and validated graph knowledge."
        )
        cleaned = strip_visual_blocks(text)
        pages = [TextPage(page_number=1, title="Framework", text=text)]
        config = PassageSelectionConfig(
            max_passages=1,
            min_chars=120,
            target_chars=260,
            max_chars=520,
            min_score=0.2,
        )

        selected, _scored, _summary = select_passages(pages, config)

        self.assertNotIn("Fig.1", cleaned)
        self.assertNotIn("Figure 1 illustrates", cleaned)
        self.assertIn("Semantic embeddings", cleaned)
        self.assertEqual(len(selected), 1)
        self.assertNotIn("Fig.1", selected[0].candidate.text)


if __name__ == "__main__":
    unittest.main()
