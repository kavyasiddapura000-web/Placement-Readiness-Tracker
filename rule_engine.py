"""Performance-Based Weak-Area Detection & Rule-Based Recommendation Engine.

Note on Architecture:
- Placement Readiness Classification uses the Random Forest ML model (ml_engine.py).
- Weak-area detection uses deterministic performance analysis against benchmarks.
- Personalized improvement suggestions use this transparent, rule-based engine.
"""

from __future__ import annotations

from typing import Any

PILLAR_CONFIG = [
    {
        "key": "aptitude_score",
        "name": "Aptitude",
        "benchmark": 75.0,
        "min_threshold": 65.0,
        "critical_threshold": 52.0,
    },
    {
        "key": "coding_score",
        "name": "Coding",
        "benchmark": 75.0,
        "min_threshold": 65.0,
        "critical_threshold": 52.0,
    },
    {
        "key": "resume_score",
        "name": "Resume",
        "benchmark": 75.0,
        "min_threshold": 65.0,
        "critical_threshold": 55.0,
    },
    {
        "key": "communication_score",
        "name": "Communication",
        "benchmark": 75.0,
        "min_threshold": 65.0,
        "critical_threshold": 52.0,
    },
    {
        "key": "mock_interview_score",
        "name": "Mock Interview",
        "benchmark": 75.0,
        "min_threshold": 65.0,
        "critical_threshold": 52.0,
    },
    {
        "key": "core_cs_score",
        "name": "Core CS",
        "benchmark": 72.0,
        "min_threshold": 62.0,
        "critical_threshold": 50.0,
    },
    {
        "key": "attendance",
        "name": "Attendance",
        "benchmark": 85.0,
        "min_threshold": 75.0,
        "critical_threshold": 65.0,
    },
]


def detect_weak_areas(
    student: dict[str, Any],
    cohort_averages: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Perform benchmark and cohort-relative performance analysis to identify weak areas."""
    cohort_averages = cohort_averages or {}
    pillars: list[dict[str, Any]] = []
    weak_areas: list[dict[str, Any]] = []

    for cfg in PILLAR_CONFIG:
        key = cfg["key"]
        score = round(float(student.get(key, 0.0)), 1)
        benchmark = cfg["benchmark"]
        min_thresh = cfg["min_threshold"]
        crit_thresh = cfg["critical_threshold"]
        cohort_avg = round(float(cohort_averages.get(key, benchmark - 5.0)), 1)
        gap = round(max(0.0, benchmark - score), 1)
        cohort_delta = round(score - cohort_avg, 1)

        if score < crit_thresh:
            status = "Critical Gap"
            severity = 3
        elif score < min_thresh:
            status = "Weak Area"
            severity = 2
        elif score < benchmark:
            status = "Developing"
            severity = 1
        else:
            status = "On Track"
            severity = 0

        entry = {
            "key": key,
            "name": cfg["name"],
            "score": score,
            "benchmark": benchmark,
            "cohort_avg": cohort_avg,
            "cohort_delta": cohort_delta,
            "gap": gap,
            "status": status,
            "severity": severity,
        }
        pillars.append(entry)
        if severity >= 2:
            weak_areas.append(entry)

    # Sort weak areas by severity desc, then score asc
    weak_areas.sort(key=lambda item: (-item["severity"], item["score"]))

    # Always identify lowest-scoring core pillar (among the 5 primary placement pillars)
    core_five = [p for p in pillars if p["key"] in {
        "aptitude_score", "coding_score", "resume_score", "communication_score", "mock_interview_score"
    }]
    lowest_pillar = min(core_five, key=lambda x: x["score"])

    return {
        "pillars": pillars,
        "weak_areas": weak_areas,
        "weak_count": len(weak_areas),
        "primary_weak_area": weak_areas[0]["name"] if weak_areas else "None (All >= 65%)",
        "lowest_pillar": lowest_pillar["name"],
        "lowest_pillar_score": lowest_pillar["score"],
    }


def generate_recommendations(student: dict[str, Any], weak_analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic Rule-Based Recommendation Engine (IF-THEN rules)."""
    apt = float(student.get("aptitude_score", 0.0))
    cod = float(student.get("coding_score", 0.0))
    res = float(student.get("resume_score", 0.0))
    comm = float(student.get("communication_score", 0.0))
    mock = float(student.get("mock_interview_score", 0.0))
    cs = float(student.get("core_cs_score", 0.0))
    att = float(student.get("attendance", 0.0))
    proj = int(student.get("projects_count", 0))

    recs: list[dict[str, Any]] = []

    # Rule 1: Aptitude
    if apt < 52:
        recs.append({
            "rule_id": "RULE-APT-01",
            "area": "Aptitude",
            "priority": "High",
            "condition": f"Aptitude ({apt}%) < Critical Threshold (52%)",
            "title": "Intensive Quantitative & Logical Foundations",
            "action_plan": "Complete 30 timed quantitative problems daily covering Percentages, Ratios, Time-Speed-Distance, and Permutations. Take 2 full-length 45-minute speed drills per week.",
            "target_metric": "Raise Aptitude score above 65% within 3 weeks",
        })
    elif apt < 65:
        recs.append({
            "rule_id": "RULE-APT-02",
            "area": "Aptitude",
            "priority": "Medium",
            "condition": f"Aptitude ({apt}%) < Minimum Readiness (65%)",
            "title": "Timed Speed & Accuracy Drills",
            "action_plan": "Practice Data Interpretation and Logical Puzzles with a strict 60-second-per-question timer; maintain an error log for recurring formulas.",
            "target_metric": "Reach 75% benchmark on weekly aptitude mock tests",
        })

    # Rule 2: Coding
    if cod < 52:
        recs.append({
            "rule_id": "RULE-COD-01",
            "area": "Coding",
            "priority": "High",
            "condition": f"Coding ({cod}%) < Critical Threshold (52%)",
            "title": "Structured DSA Bootcamp (Arrays, Strings & Hashing)",
            "action_plan": "Solve 2 Easy + 1 Medium problem daily on Arrays, Two-Pointers, Sliding Window, and HashMaps. Focus on dry-running edge cases and O(N) time complexity.",
            "target_metric": "Solve 45 curated DSA problems & hit 65% in coding tests",
        })
    elif cod < 65:
        recs.append({
            "rule_id": "RULE-COD-02",
            "area": "Coding",
            "priority": "Medium",
            "condition": f"Coding ({cod}%) < Minimum Readiness (65%)",
            "title": "Intermediate Problem Solving (Trees, Graphs & DP)",
            "action_plan": "Transition to Medium-level Recursion, BFS/DFS, and Dynamic Programming patterns. Participate in 2 bi-weekly timed coding contests.",
            "target_metric": "Achieve >= 75% pass rate on timed coding rounds",
        })

    # Rule 3: Resume & Projects
    if res < 65 or proj < 2:
        recs.append({
            "rule_id": "RULE-RES-01",
            "area": "Resume",
            "priority": "High" if res < 55 else "Medium",
            "condition": f"Resume ATS ({res}%) < 65% or Projects ({proj}) < 2",
            "title": "ATS Keyword Optimization & Impact Quantification",
            "action_plan": "Rewrite project bullets using the XYZ formula (Accomplished X by doing Y resulting in Z metrics), deploy at least 2 full-stack/ML projects with GitHub READMEs, and run an ATS check.",
            "target_metric": "Achieve >= 78% Resume ATS compatibility score",
        })

    # Rule 4: Communication
    if comm < 65:
        recs.append({
            "rule_id": "RULE-COM-01",
            "area": "Communication",
            "priority": "High" if comm < 52 else "Medium",
            "condition": f"Communication ({comm}%) < Minimum Readiness (65%)",
            "title": "STAR-Method Storytelling & Structured Speaking",
            "action_plan": "Record 3-minute project walkthroughs and HR answers using the Situation-Task-Action-Result (STAR) framework. Join 2 peer group discussions weekly.",
            "target_metric": "Score >= 75% on next verbal & HR evaluation",
        })

    # Rule 5: Mock Interviews
    if mock < 65:
        recs.append({
            "rule_id": "RULE-MOCK-01",
            "area": "Mock Interview",
            "priority": "High" if mock < 52 else "Medium",
            "condition": f"Mock Interview ({mock}%) < Minimum Readiness (65%)",
            "title": "Simulated Technical & HR Mock Panels",
            "action_plan": "Schedule 2 live 45-minute mock interviews per week covering live coding think-aloud, project deep-dives, and behavioral questions with faculty feedback.",
            "target_metric": "Cross 75% overall panel evaluation score",
        })

    # Rule 6: Core CS
    if cs < 62:
        recs.append({
            "rule_id": "RULE-CS-01",
            "area": "Core CS",
            "priority": "Medium",
            "condition": f"Core CS ({cs}%) < Minimum Threshold (62%)",
            "title": "Core CS Revision (DBMS, OS, CN & OOPs)",
            "action_plan": "Review SQL joins/normalization, OS scheduling & deadlocks, HTTP/TCP networking, and OOP design principles using 1-page revision sheets.",
            "target_metric": "Score >= 72% on Core CS MCQ assessments",
        })

    # Rule 7: Attendance
    if att < 75:
        recs.append({
            "rule_id": "RULE-ATT-01",
            "area": "Attendance",
            "priority": "High" if att < 65 else "Medium",
            "condition": f"Training Attendance ({att}%) < Eligibility Cutoff (75%)",
            "title": "Restore Placement Training Eligibility",
            "action_plan": "Attend all upcoming placement cell workshops, aptitude labs, and mock drives without absence to meet campus recruitment eligibility cutoffs.",
            "target_metric": "Maintain >= 85% cumulative training attendance",
        })

    # Rule 8: Compound Technical Gap Rule
    if cod >= 70 and mock < 65 and comm < 68:
        recs.append({
            "rule_id": "RULE-SYN-01",
            "area": "Interview Translation",
            "priority": "Medium",
            "condition": "Strong Coding (>=70%) paired with Low Mock/Communication (<68%)",
            "title": "Bridge Coding Skill to Verbal Interview Articulation",
            "action_plan": "Practice narrating your algorithm thought process aloud before writing code during mock sessions—recruiters evaluate clarity as much as correctness.",
            "target_metric": "Convert coding strength into >= 78% mock interview score",
        })

    # Rule 9: Maintenance / Advanced Tier (when no weak areas exist)
    if not recs:
        recs.append({
            "rule_id": "RULE-ADV-01",
            "area": "All Pillars",
            "priority": "Maintenance",
            "condition": "All core pillars meet or exceed placement readiness thresholds",
            "title": "Target Tier-1 Product Companies & System Design",
            "action_plan": "Shift focus to System Design fundamentals (LLD/HLD), company-specific mock rounds, and hard competitive coding sets to maximize Dream/Super-Dream offers.",
            "target_metric": "Sustain >= 85% across mock interviews & coding rounds",
        })

    return recs
