from __future__ import annotations

import io
import unittest

from app import create_app


def build_sample_pdf(pages_text: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF byte payload readable by pypdf."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_ids: list[int] = []
    next_id = 4
    page_entries: list[bytes] = []

    for text in pages_text:
        content_id = next_id
        page_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)

        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT\n/F1 12 Tf\n72 720 Td\n({safe}) Tj\nET\n".encode("latin-1", "replace")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream\nendobj\n"
        )
        page_obj = (
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n"
        ).encode("ascii")
        page_entries.append(content_obj)
        page_entries.append(page_obj)

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.extend(page_entries)

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(body)


class LearningAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_home_and_status(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"ScholarAI", home.data)

        status = self.client.get("/api/status")
        self.assertEqual(status.status_code, 200)
        data = status.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("capabilities", data)

    def test_module1_pdf_upload_rag_summary_compare(self) -> None:
        pdf1 = build_sample_pdf([
            "Newton second law states that force equals mass times acceleration in classical mechanics.",
            "Kinetic energy is half of mass multiplied by velocity squared during motion.",
        ])
        pdf2 = build_sample_pdf([
            "Thermodynamics studies heat transfer, entropy, and conservation of energy in systems.",
            "Force and energy conservation link mechanics and thermodynamics principles.",
        ])

        resp = self.client.post(
            "/api/docs/upload",
            data={
                "files": [
                    (io.BytesIO(pdf1), "mechanics.pdf"),
                    (io.BytesIO(pdf2), "thermo.pdf"),
                ],
                "use_ocr": "false",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        up = resp.get_json()
        self.assertEqual(len(up["uploaded"]), 2)
        doc_ids = [d["doc_id"] for d in up["uploaded"]]

        # Ask RAG question with page citations
        ask = self.client.post(
            "/api/docs/ask",
            json={"question": "What does Newton second law state about force?", "doc_ids": doc_ids},
        )
        self.assertEqual(ask.status_code, 200)
        ask_data = ask.get_json()
        self.assertIn("force", ask_data["answer"].lower())
        self.assertTrue(len(ask_data["citations"]) >= 1)
        self.assertEqual(ask_data["citations"][0]["page_num"], 1)

        # Summarize
        summ = self.client.post("/api/docs/summarize", json={"doc_id": doc_ids[0]})
        self.assertEqual(summ.status_code, 200)
        self.assertIn("mechanics.pdf", summ.get_json()["summary"])

        # Compare 2 PDFs
        comp = self.client.post("/api/docs/compare", json={"doc_ids": doc_ids})
        self.assertEqual(comp.status_code, 200)
        comp_data = comp.get_json()
        self.assertEqual(len(comp_data["doc_profiles"]), 2)

    def test_module2_personal_tutor_bilingual_and_math(self) -> None:
        res = self.client.post(
            "/api/tutor/explain",
            json={
                "query": "2x + 4 = 10",
                "subject": "Mathematics",
                "mode": "guided",
                "language": "bilingual",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["language"], "bilingual")
        self.assertTrue(any("3" in step for step in data["steps"]))
        self.assertTrue(len(data["hints"]) >= 2)

    def test_module3_exam_generate_evaluate_and_past_papers(self) -> None:
        gen = self.client.post(
            "/api/exam/generate",
            json={
                "subject": "Biology",
                "topic": "Photosynthesis converts sunlight into chemical energy in chloroplasts",
                "question_type": "mixed",
                "difficulty": "medium",
                "count": 3,
            },
        )
        self.assertEqual(gen.status_code, 200)
        quiz = gen.get_json()
        self.assertEqual(len(quiz["questions"]), 3)

        answers = {}
        for q in quiz["questions"]:
            answers[q["id"]] = q["options"][0] if q["options"] else "Photosynthesis energy chloroplast"

        ev = self.client.post(
            "/api/exam/evaluate",
            json={"quiz_id": quiz["quiz_id"], "answers": answers},
        )
        self.assertEqual(ev.status_code, 200)
        ev_data = ev.get_json()
        self.assertIn("percentage", ev_data)
        self.assertIn("next_adaptive_difficulty", ev_data)

        papers = self.client.post(
            "/api/exam/analyze-papers",
            json={
                "text": (
                    "1. Explain photosynthesis and light reactions.\n"
                    "2. Discuss photosynthesis rate factors.\n"
                    "3. Explain cellular respiration and photosynthesis cycle.\n"
                )
            },
        )
        self.assertEqual(papers.status_code, 200)
        pdata = papers.get_json()
        self.assertEqual(pdata["total_questions_detected"], 3)
        self.assertTrue(any(t["topic"].lower() == "photosynthesis" for t in pdata["frequent_topics"]))

    def test_module4_planner_revision_and_recommendations(self) -> None:
        plan = self.client.post(
            "/api/planner/generate",
            json={
                "subjects": ["Physics", "Chemistry"],
                "daily_hours": 3,
                "weak_topics": ["Thermodynamics"],
            },
        )
        self.assertEqual(plan.status_code, 200)
        self.assertTrue(len(plan.get_json()["schedule"]) >= 1)

        history = [
            {"subject": "Physics", "percentage": 55, "weak_topics": [{"topic": "Optics", "accuracy": 40}]}
        ]
        rev = self.client.post("/api/planner/revision", json={"quiz_history": history})
        self.assertEqual(rev.status_code, 200)
        self.assertTrue(len(rev.get_json()["revision_schedule"]) >= 1)

        rec = self.client.post("/api/learning/recommendations", json={"quiz_history": history})
        self.assertEqual(rec.status_code, 200)
        self.assertEqual(rec.get_json()["adaptive_difficulty"], "easy")

    def test_module5_smart_learning_tools(self) -> None:
        for tool_type in ("flashcards", "notes", "mindmap", "assignment", "presentation"):
            res = self.client.post(
                "/api/tools/generate",
                json={"tool_type": tool_type, "topic": "Neural Networks"},
            )
            self.assertEqual(res.status_code, 200)
            payload = res.get_json()
            self.assertEqual(payload["tool_type"], tool_type)

        fmt = self.client.post(
            "/api/tools/format-transcript",
            json={"transcript": "Today we covered gradient descent. It minimizes loss iteratively."},
        )
        self.assertEqual(fmt.status_code, 200)
        self.assertIn("Structured Lecture Notes", fmt.get_json()["notes"])


if __name__ == "__main__":
    unittest.main()
