#!/usr/bin/env python3
"""
Offline Unit & Integration Tests for `ml/campaign_engine.py`.
Compatible with both `python3 -m unittest` and `pytest`.
"""

import os
import sys
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(ROOT_DIR, "ml")
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

import campaign_engine as ce  # noqa: E402


def _unit_vec(seed: int, dim: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _perturbed_vec(base: np.ndarray, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base + noise * rng.normal(size=base.shape).astype(np.float32)
    return v / np.linalg.norm(v)


class TestCampaignEngine(unittest.TestCase):
    def test_entity_extractor_normalization_and_hotline_exclusion(self):
        ext = ce.EntityExtractor(hmac_secret="unit-test-secret")
        txt1 = "Lien he 090-123-4567 hoac chuyen khoan 19031234567890 tai https://bocongan-gov.online/VNeID-2026.apk, tong dai 18001090."
        txt2 = "Goi +84901234567 ngay! Link http://www.bocongan-gov.online/VNeID-2026.apk."
        e1 = ext.extract_hmac(txt1)
        e2 = ext.extract_hmac(txt2)

        # Phone +84 and formatted 090-123-4567 must hash identically
        self.assertEqual(e1.phones, e2.phones)
        self.assertEqual(len(e1.phones), 1)
        # URL trailing comma/period stripped and www normalized -> identical URL & domain HMAC
        self.assertEqual(e1.urls, e2.urls)
        self.assertEqual(e1.domains, e2.domains)
        # Account 19031234567890 captured, official hotline 18001090 excluded
        self.assertEqual(len(e1.accounts), 1)

    def test_privacy_guard_blocks_raw_pii_and_allows_sanitized(self):
        raw = "Goi 090-000-041-7 hoac gui ve test@example.com, STK 123456789012, hotline 19001234."
        self.assertTrue(len(ce.find_raw_pii_leaks(raw)) >= 2)
        with self.assertRaises(ValueError):
            ce.assert_no_raw_pii(raw)

        clean = ce.sanitize_for_llm(raw)
        self.assertIn("[PHONE]", clean)
        self.assertIn("[EMAIL]", clean)
        self.assertIn("[NUMBER]", clean)
        self.assertIn("19001234", clean)  # hotline preserved
        ce.assert_no_raw_pii(clean)

    def test_action_extractor_and_jaccard(self):
        act = ce.ActionExtractor()
        a1 = act.extract("BHXH: truy cap https://fake.site/VssID.apk de tai app va nhap ma OTP.")
        a2 = act.extract("Cong an yeu cau cai dat VNeID ban moi, cung cap ma OTP gap!")
        self.assertIn("click_link", a1)
        self.assertIn("install_app", a1)
        self.assertIn("share_otp_secret", a1)
        self.assertIn("install_app", a2)
        self.assertIn("share_otp_secret", a2)
        self.assertGreater(act.jaccard(a1, a2), 0.3)

    def test_incremental_linking_dedup_and_expiry(self):
        cfg = ce.CampaignEngineConfig(link_threshold=0.72, expiry_days=90.0, reporter_dedup_hours=24.0)
        eng = ce.CampaignEngine(cfg)
        base_v = _unit_vec(1)
        other_v = _unit_vec(999)
        t0 = datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc)

        r1 = ce.ReportItem(
            report_id="r1",
            sanitized_text="Thong bao phat nguoi truy cap https://csgt-fake.cc/vneid.apk",
            embedding=base_v,
            timestamp=t0,
            reporter_id="rep_A",
            actions={"click_link", "install_app", "urgency_threat"},
        )
        # Same reporter within 24h -> linked but deduplicated (does not inflate unique_reporters)
        r1_dup = ce.ReportItem(
            report_id="r1_dup",
            sanitized_text="Thong bao phat nguoi truy cap https://csgt-fake.cc/vneid.apk",
            embedding=_perturbed_vec(base_v, 0.02, 2),
            timestamp=t0 + timedelta(hours=2),
            reporter_id="rep_A",
            actions={"click_link", "install_app", "urgency_threat"},
        )
        # Independent reporter -> links & increments reporter count
        r2 = ce.ReportItem(
            report_id="r2",
            sanitized_text="Canh bao phat nguoi cai dat VNeID tai https://csgt-fake.cc/vneid.apk",
            embedding=_perturbed_vec(base_v, 0.05, 3),
            timestamp=t0 + timedelta(hours=12),
            reporter_id="rep_B",
            actions={"click_link", "install_app", "urgency_threat"},
        )
        # Unrelated campaign -> new cluster
        r3 = ce.ReportItem(
            report_id="r3",
            sanitized_text="Chuc mung trung thuong vot cau long phi ship 30k",
            embedding=other_v,
            timestamp=t0 + timedelta(hours=13),
            reporter_id="rep_C",
            actions={"lure_reward_job", "transfer_money"},
        )
        # Expired (>90 days later) -> must NOT link to r1
        r_expired = ce.ReportItem(
            report_id="r_exp",
            sanitized_text="Thong bao phat nguoi truy cap https://csgt-fake.cc/vneid.apk",
            embedding=base_v,
            timestamp=t0 + timedelta(days=95),
            reporter_id="rep_D",
            actions={"click_link", "install_app", "urgency_threat"},
        )

        c1, _, _, new1 = eng.ingest_report(r1)
        c1_dup, _, _, new1_dup = eng.ingest_report(r1_dup)
        c2, _, _, new2 = eng.ingest_report(r2)
        c3, _, _, new3 = eng.ingest_report(r3)
        c_exp, _, _, new_exp = eng.ingest_report(r_expired)

        self.assertTrue(new1)
        self.assertFalse(new1_dup)
        self.assertEqual(c1, c1_dup)
        self.assertEqual(c1, c2)
        self.assertNotEqual(c1, c3)
        self.assertTrue(new3)
        self.assertTrue(new_exp)
        self.assertNotEqual(c1, c_exp)
        self.assertEqual(eng.campaigns[c1].unique_reporter_count, 2)

    def test_priority_score_ordering_burst_gt_steady_gt_old(self):
        ref = datetime(2026, 11, 28, 23, 59, tzinfo=timezone.utc)
        v = _unit_vec(7)

        def _make_cluster(cid: str, days_ago_list):
            camp = ce.CampaignCluster(campaign_id=cid, centroid=v.copy())
            for i, d in enumerate(days_ago_list):
                camp.add_report(
                    ce.ReportItem(
                        report_id=f"{cid}_{i}",
                        sanitized_text="Gia danh cong an yeu cau chuyen khoan va gui ma OTP",
                        embedding=v,
                        timestamp=ref - timedelta(days=d),
                        reporter_id=f"rep_{cid}_{i}",
                        actions={"urgency_threat", "transfer_money", "share_otp_secret"},
                        channel="zalo" if i % 2 == 0 else "sms",
                        risk_probability=0.95,
                    )
                )
            return camp

        c_burst = _make_cluster("BURST", [0.1, 0.2, 0.4, 0.5, 0.8, 1.0, 1.2, 1.5])
        c_steady = _make_cluster("STEADY", [1.0, 3.0, 5.0, 7.0, 9.0, 10.0, 12.0, 13.0])
        c_old = _make_cluster("OLD", [8.0, 9.0, 10.0, 11.0, 12.0, 12.5, 13.0, 13.5])

        p_burst = ce.compute_priority_score(c_burst, ref)["priority_score"]
        p_steady = ce.compute_priority_score(c_steady, ref)["priority_score"]
        p_old = ce.compute_priority_score(c_old, ref)["priority_score"]

        self.assertGreater(p_burst, p_steady)
        self.assertGreater(p_steady, p_old)

    def test_hybrid_summarizer_ctfidf_fallback_and_prompt_privacy(self):
        v = _unit_vec(11)
        ref = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
        camp = ce.CampaignCluster(campaign_id="CAMP-0001", centroid=v.copy())
        for i in range(6):
            camp.add_report(
                ce.ReportItem(
                    report_id=f"rep_{i}",
                    sanitized_text="BHXH Viet Nam thong bao chi tra ho tro, dang nhap VssID tai https://bhxh-fake.site/app.apk",
                    ctfidf_text="bhxh viet nam thong bao chi tra ho tro dang nhap vssid",
                    embedding=v,
                    timestamp=ref - timedelta(hours=i),
                    reporter_id=f"u_{i}",
                    actions={"click_link", "install_app"},
                    channel="sms",
                )
            )

        summarizer = ce.HybridCampaignSummarizer(api_key=None, min_reports_for_llm=5)
        res = summarizer.summarize_campaigns([camp], enable_llm=True)
        self.assertIn("CAMP-0001", res)
        self.assertEqual(res["CAMP-0001"]["source"], "ctfidf_fallback")
        self.assertTrue(len(res["CAMP-0001"]["ctfidf_keywords"]) > 0)

        # Prompt builder must pass strict zero-PII guard
        prompt = ce.build_gemini_campaign_prompt(camp, res["CAMP-0001"]["ctfidf_keywords"])
        ce.assert_no_raw_pii(prompt)
        self.assertIn("CAMP-0001", prompt)

    def test_clustering_metrics_exactness(self):
        y_true = ["A", "A", "A", "B", "B", "B"]
        y_perfect = [0, 0, 0, 1, 1, 1]
        bc = ce.bcubed_precision_recall_f1(y_true, y_perfect)
        self.assertEqual(bc["bcubed_f1"], 1.0)
        self.assertEqual(ce.adjusted_rand_index(y_true, y_perfect), 1.0)
        self.assertEqual(ce.normalized_mutual_info(y_true, y_perfect), 1.0)

    def test_four_branch_lifecycle_verified_pending_variant_emerging(self):
        cfg = ce.CampaignEngineConfig(
            link_threshold=0.74,
            variant_threshold=0.60,
            min_reporters_for_review=3,
        )
        eng = ce.CampaignEngine(cfg)
        base_v = _unit_vec(101)
        orth_v = _unit_vec(202)
        # Construct a vector with cosine ~0.68 relative to base_v (for variant branch)
        orth_comp = orth_v - float(np.dot(orth_v, base_v)) * base_v
        orth_comp = orth_comp / np.linalg.norm(orth_comp)
        variant_v = (0.68 * base_v + np.sqrt(1.0 - 0.68 ** 2) * orth_comp).astype(np.float32)
        variant_v = variant_v / np.linalg.norm(variant_v)
        far_v = orth_comp.astype(np.float32)

        t0 = datetime(2026, 11, 25, 9, 0, tzinfo=timezone.utc)

        # 1. First 2 reports -> emerging (no LLM / no human review yet)
        r1 = eng.ingest_report_detailed(ce.ReportItem("a1", "Gia danh cong an", base_v, t0, "u1", actions={"urgency_threat"}))
        self.assertEqual(r1["action_taken"], "created_emerging")
        self.assertFalse(r1["needs_llm_summary"])
        self.assertFalse(r1["needs_human_review"])

        r2 = eng.ingest_report_detailed(ce.ReportItem("a2", "Gia danh cong an", base_v, t0 + timedelta(hours=1), "u2", actions={"urgency_threat"}))
        self.assertEqual(r2["action_taken"], "merged_emerging")
        self.assertFalse(r2["needs_human_review"])

        # 2. 3rd independent report -> promotes to pending_review + triggers LLM summary
        r3 = eng.ingest_report_detailed(ce.ReportItem("a3", "Gia danh cong an", base_v, t0 + timedelta(hours=2), "u3", actions={"urgency_threat"}))
        self.assertEqual(r3["action_taken"], "promoted_to_pending")
        self.assertEqual(r3["status"], "pending_review")
        self.assertTrue(r3["needs_llm_summary"])
        self.assertTrue(r3["needs_human_review"])
        cid_main = r3["campaign_id"]

        # 3. Variant report (0.60 <= S < 0.74 vs pending_review) -> creates child variant
        # C=0.68, B=0.50 (shared urgency_threat + new transfer_money), T=exp(-1/7)~0.87 => S~0.682
        rv = eng.ingest_report_detailed(
            ce.ReportItem(
                "v1",
                "Bien the cong an",
                variant_v,
                t0 + timedelta(days=1),
                "u4",
                actions={"urgency_threat", "transfer_money"},
            )
        )
        self.assertEqual(rv["action_taken"], "created_variant")
        self.assertEqual(rv["parent_campaign_id"], cid_main)
        self.assertEqual(rv["status"], "emerging")
        self.assertFalse(rv["needs_human_review"])

        # 4. Approve main campaign -> verified; new matching report silently updates stats without re-queuing
        eng.mark_campaign_verified(cid_main)
        r4 = eng.ingest_report_detailed(ce.ReportItem("a4", "Gia danh cong an", base_v, t0 + timedelta(hours=3), "u5", actions={"urgency_threat"}))
        self.assertEqual(r4["action_taken"], "merged_verified")
        self.assertEqual(r4["status"], "verified")
        self.assertFalse(r4["needs_human_review"])
        self.assertFalse(r4["needs_llm_summary"])
        self.assertEqual(eng.campaigns[cid_main].unique_reporter_count, 4)

        # 5. Unrelated report (S < 0.60) -> new emerging campaign (no parent, no LLM)
        rf = eng.ingest_report_detailed(ce.ReportItem("f1", "Trung thuong xe may", far_v, t0 + timedelta(days=6), "u6", actions={"lure_reward_job"}))
        self.assertEqual(rf["action_taken"], "created_emerging")
        self.assertIsNone(rf["parent_campaign_id"])
        self.assertFalse(rf["needs_llm_summary"])

    def test_simulated_campaigns_v8_csv_compatibility(self):
        csv_path = os.path.join(ROOT_DIR, "data_processed", "campaigns", "simulated_campaigns_v8.csv")
        if not os.path.exists(csv_path):
            self.skipTest("simulated_campaigns_v8.csv not present")
        df = pd.read_csv(csv_path, low_memory=False)
        self.assertEqual(len(df), 3236)

        # Verify 0 raw PII leaks across entire benchmark dataset
        leaks = [i for i, txt in enumerate(df["sanitized_text"].astype(str)) if ce.find_raw_pii_leaks(txt)]
        self.assertEqual(leaks, [], f"Found raw PII leaks at rows: {leaks[:5]}")

        # Verify HMAC entity parsing & action extraction on sample rows
        act_ext = ce.ActionExtractor()
        parsed_non_empty = 0
        for row in df.head(50).to_dict(orient="records"):
            ents = ce.EntityExtractor.from_precomputed_row(row)
            if not ents.is_empty():
                parsed_non_empty += 1
            _ = act_ext.extract(str(row["sanitized_text"]))
        self.assertGreater(parsed_non_empty, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
