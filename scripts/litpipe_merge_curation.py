"""Deterministically consolidate and validate curated literature records into one canonical dataset."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "curation_outputs"
FINAL_PATH = OUT_DIR / "curated_literature_dataset.json"

PILLAR_ALIASES: dict[str, str] = {
    "B1_Allosteric_Cryptic_Benchmark_Design": "BD1_Allosteric_Cryptic_Benchmark_Design",
    "B2_MultiScale_DeLeaking_CleanSplits": "BD2_MultiScale_DeLeaking_CleanSplits",
    "B3_Artifact_Filtering_Physical_Validity": "BD3_Artifact_Filtering_Physical_Validity",
    "E1": "E1_Metric_Neutrality_Prevalence_Bias",
    "E2": "E2_Statistical_Benchmarking_ROPE",
    "E3": "E3_Structural_Bio_Benchmarking_Neutrality",
}

PILLAR_ORDER: dict[str, int] = {
    "P1_Allostery_ENM": 1,
    "P2_Quantum_Propagation_NISQ": 2,
    "P3_Targets_Benchmarks": 3,
    "P4_Static_ML_Hybrid_QAI": 4,
    "B1_Ensemble_Thermodynamics": 5,
    "B2_Topology_Kirchhoff_Modes": 6,
    "B3_Physicochemical_Networks_Frustration": 7,
    "B4_Disorder_Evolution_Target_Biochemistry": 8,
    "M1_Benchmark_Datasets_Deleaking": 9,
    "M2_Evaluation_Metrics_Controls": 10,
    "D1_Quantum_Verification_Dequantization": 11,
    "D2_Biophysics_Causality_Power_CoarseGraining": 12,
    "A1_Agile_Scientific_Discovery_Loops": 13,
    "A2_AI_Agent_Verification_AntiBias": 14,
    "A3_MultiAgent_Debiasing_Adversarial_Verification": 15,
    "A4_Citation_Entailment_Scientific_Factuality": 16,
    "A5_Frontier_AI_Science_Ops_Reproducibility": 17,
    "Q1_Allosteric_vs_Orthosteric_vs_Decoy_Pockets": 18,
    "Q2_Cryptic_Sites_vs_Transient_Breathing_Cavities": 19,
    "Q3_Environmental_External_Perturbations": 20,
    "Q4_Bidirectional_Impact_and_Cooperativity": 21,
    "BD1_Allosteric_Cryptic_Benchmark_Design": 22,
    "BD2_MultiScale_DeLeaking_CleanSplits": 23,
    "BD3_Artifact_Filtering_Physical_Validity": 24,
    "E1_Metric_Neutrality_Prevalence_Bias": 25,
    "E2_Statistical_Benchmarking_ROPE": 26,
    "E3_Structural_Bio_Benchmarking_Neutrality": 27,
}

PILLAR_TO_WAVE: dict[str, str] = {
    "P1_Allostery_ENM": "wave1_quantum_allostery",
    "P2_Quantum_Propagation_NISQ": "wave1_quantum_allostery",
    "P3_Targets_Benchmarks": "wave1_quantum_allostery",
    "P4_Static_ML_Hybrid_QAI": "wave1_quantum_allostery",
    "B1_Ensemble_Thermodynamics": "wave2_biophysics",
    "B2_Topology_Kirchhoff_Modes": "wave2_biophysics",
    "B3_Physicochemical_Networks_Frustration": "wave2_biophysics",
    "B4_Disorder_Evolution_Target_Biochemistry": "wave2_biophysics",
    "M1_Benchmark_Datasets_Deleaking": "wave2_methodology",
    "M2_Evaluation_Metrics_Controls": "wave2_methodology",
    "D1_Quantum_Verification_Dequantization": "wave2_discovery",
    "D2_Biophysics_Causality_Power_CoarseGraining": "wave2_discovery",
    "A1_Agile_Scientific_Discovery_Loops": "wave3_assurance",
    "A2_AI_Agent_Verification_AntiBias": "wave3_assurance",
    "A3_MultiAgent_Debiasing_Adversarial_Verification": "wave4_assurance_v2",
    "A4_Citation_Entailment_Scientific_Factuality": "wave4_assurance_v2",
    "A5_Frontier_AI_Science_Ops_Reproducibility": "wave4_assurance_v2",
    "Q1_Allosteric_vs_Orthosteric_vs_Decoy_Pockets": "wave4_allostery_determinants",
    "Q2_Cryptic_Sites_vs_Transient_Breathing_Cavities": "wave4_allostery_determinants",
    "Q3_Environmental_External_Perturbations": "wave4_allostery_determinants",
    "Q4_Bidirectional_Impact_and_Cooperativity": "wave4_allostery_determinants",
    "BD1_Allosteric_Cryptic_Benchmark_Design": "wave4_benchmark_design",
    "BD2_MultiScale_DeLeaking_CleanSplits": "wave4_benchmark_design",
    "BD3_Artifact_Filtering_Physical_Validity": "wave4_benchmark_design",
    "E1_Metric_Neutrality_Prevalence_Bias": "wave4_evaluation_neutrality",
    "E2_Statistical_Benchmarking_ROPE": "wave4_evaluation_neutrality",
    "E3_Structural_Bio_Benchmarking_Neutrality": "wave4_evaluation_neutrality",
}



def normalize_doi(val: Any) -> str:
    """Normalize a DOI string to lowercase bare identifier (without scheme/prefix)."""
    if not isinstance(val, str) or not val.strip():
        return ""
    s = val.strip().lower()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:", "", s)
    return s.strip()


def _parse_year(val: Any) -> int:
    """Safely parse publication year for deterministic sorting (rejects bool)."""
    if isinstance(val, bool):
        return 0
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return 0


def _normalize_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Return a schema-normalized copy of a literature record."""
    out = dict(rec)

    raw_pillar = str(out.get("pillar", "")).strip()
    pillar = PILLAR_ALIASES.get(raw_pillar, raw_pillar)
    if pillar:
        out["pillar"] = pillar

    if not out.get("wave") and pillar in PILLAR_TO_WAVE:
        out["wave"] = PILLAR_TO_WAVE[pillar]

    paper_id = str(out.get("paper_id", "")).strip()
    if paper_id:
        out["paper_id"] = paper_id

    doi = normalize_doi(out.get("doi"))
    if not doi and paper_id.lower().startswith("doi:"):
        doi = normalize_doi(paper_id)
    if doi:
        out["doi"] = doi

    if "provenance" not in out or not isinstance(out["provenance"], dict):
        prov: dict[str, Any] = {}
        if paper_id:
            prov["paper_id"] = paper_id
        if out.get("source"):
            prov["source"] = out["source"]
        if out.get("openalex_id"):
            prov["openalex_id"] = out["openalex_id"]
        if doi:
            prov["doi_url"] = f"https://doi.org/{doi}"
        if prov:
            out["provenance"] = prov

    return out


def validate_provenance(
    rec: dict[str, Any],
    root: Path = ROOT,
    verify_local_files: bool = False,
) -> str | None:
    """Validate provenance fields; return error message if invalid, else None."""
    prov = rec.get("provenance")
    if not isinstance(prov, dict) or not prov:
        return "missing or non-dict provenance"

    if "file_path" in prov:
        file_path = prov.get("file_path")
        if not isinstance(file_path, str) or not file_path.strip():
            return "missing or empty provenance.file_path"
        if file_path != file_path.strip():
            return f"provenance.file_path has leading/trailing whitespace: {file_path!r}"
        if file_path.startswith("..") or Path(file_path).is_absolute():
            return f"provenance.file_path must be workspace-relative without '..': {file_path}"

        rel_path = Path(file_path)
        if ".." in rel_path.parts:
            return f"provenance.file_path contains parent traversal: {file_path}"

        resolved_root = root.resolve()
        resolved_target = (resolved_root / rel_path).resolve()
        try:
            resolved_target.relative_to(resolved_root)
        except ValueError:
            return f"provenance.file_path escapes workspace: {file_path}"

        if verify_local_files and not resolved_target.is_file():
            return f"provenance.file_path does not exist on disk: {file_path}"

        if "target_text" in prov:
            target_text = prov.get("target_text")
            if not isinstance(target_text, str) or not target_text.strip():
                return "missing or empty provenance.target_text"
        else:
            return "missing or empty provenance.target_text"
    else:
        api_keys = ("source", "source_api", "doi_url", "openalex_id", "epmc_url")
        if not any(isinstance(prov.get(k), str) and prov[k].strip() for k in api_keys):
            return "provenance must specify file_path or API verification metadata"
        if "target_text" in prov:
            target_text = prov.get("target_text")
            if not isinstance(target_text, str) or not target_text.strip():
                return "empty provenance.target_text"

    return None


def _extract_records(data: Any) -> list[Any] | None:
    """Extract a list of records from canonical list, single dict, or wrapper dict."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if isinstance(data.get("papers"), list):
            return data["papers"]
        return [data]
    return None


def _merge_metadata(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    """Preserve primary record while backfilling missing identifiers and secondary pillars."""
    merged = dict(primary)
    sec_pillars = list(merged.get("secondary_pillars", []))
    sec_pillar = secondary.get("pillar")
    if (
        isinstance(sec_pillar, str)
        and sec_pillar
        and sec_pillar != merged.get("pillar")
        and sec_pillar not in sec_pillars
    ):
        sec_pillars.append(sec_pillar)
    for sp in secondary.get("secondary_pillars", []):
        if isinstance(sp, str) and sp and sp != merged.get("pillar") and sp not in sec_pillars:
            sec_pillars.append(sp)
    if sec_pillars:
        merged["secondary_pillars"] = sorted(
            sec_pillars,
            key=lambda p: (PILLAR_ORDER.get(p, 99), p),
        )

    for key in ("doi", "pmid", "pmcid", "openalex_id", "venue", "journal", "cited_by_count"):
        if not merged.get(key) and secondary.get(key):
            merged[key] = secondary[key]

    return merged


def merge_curation_outputs(
    out_dir: Path = OUT_DIR,
    root: Path = ROOT,
    final_path: Path | None = None,
    verify_local_files: bool = False,
) -> dict[str, Any]:
    """Validate canonical dataset and merge any drop-in JSON shards with DOI/paper_id deduplication."""
    final_out = final_path or (out_dir / "curated_literature_dataset.json")
    final_resolved = final_out.resolve()

    input_paths: list[Path] = []
    if final_out.is_file():
        input_paths.append(final_out)

    for path in sorted(out_dir.glob("*.json")):
        if (
            path.resolve() == final_resolved
            or path.name.endswith(("_curated_dataset.json", ".raw.json", ".verification_report.json"))
        ):
            continue
        input_paths.append(path)

    by_key: dict[str, dict[str, Any]] = {}
    doi_to_key: dict[str, str] = {}
    records_without_id: list[dict[str, Any]] = []
    empty_files: list[str] = []
    invalid_files: list[str] = []
    duplicate_paper_ids: list[str] = []

    for path in input_paths:
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            invalid_files.append(f"{path.name}: {exc}")
            continue

        extracted = _extract_records(raw_data)
        if not extracted:
            empty_files.append(path.name)
            continue

        for raw_rec in extracted:
            if not isinstance(raw_rec, dict):
                invalid_files.append(f"{path.name}: non-dict record")
                continue

            rec = _normalize_record(raw_rec)
            err = validate_provenance(rec, root=root, verify_local_files=verify_local_files)
            if err is not None:
                invalid_files.append(f"{path.name}: {err}")
                continue

            paper_id = rec.get("paper_id")
            doi = normalize_doi(rec.get("doi"))

            existing_key: str | None = None
            if doi and doi in doi_to_key:
                existing_key = doi_to_key[doi]
            elif isinstance(paper_id, str) and paper_id.strip():
                candidate_key = paper_id.strip().lower()
                if candidate_key in by_key:
                    existing_key = candidate_key

            if existing_key is not None:
                existing = by_key[existing_key]
                existing_rank = PILLAR_ORDER.get(str(existing.get("pillar", "")), 99)
                new_rank = PILLAR_ORDER.get(str(rec.get("pillar", "")), 99)
                if new_rank < existing_rank:
                    by_key[existing_key] = _merge_metadata(rec, existing)
                else:
                    by_key[existing_key] = _merge_metadata(existing, rec)
                if doi:
                    doi_to_key[doi] = existing_key
                duplicate_paper_ids.append(
                    str(by_key[existing_key].get("paper_id", paper_id or doi)).strip()
                )
            elif isinstance(paper_id, str) and paper_id.strip():
                key = paper_id.strip().lower()
                by_key[key] = rec
                if doi:
                    doi_to_key[doi] = key
            else:
                records_without_id.append(rec)

    records = list(by_key.values()) + records_without_id
    records.sort(
        key=lambda r: (
            PILLAR_ORDER.get(str(r.get("pillar", "")), 99),
            -_parse_year(r.get("year")),
            str(r.get("paper_id", "")),
        )
    )

    final_out.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    pil_counts = Counter(r.get("pillar", "unknown") for r in records)
    wave_counts = Counter(r.get("wave", "unknown") for r in records)
    return {
        "total_curated_records": len(records),
        "by_wave": dict(wave_counts),
        "by_pillar": dict(pil_counts),
        "duplicate_paper_ids": sorted(set(duplicate_paper_ids)),
        "empty_or_unreadable_files": empty_files,
        "invalid_files": invalid_files,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate and consolidate curated literature dataset."
    )
    parser.add_argument(
        "--verify-local-files",
        action="store_true",
        help="Verify that gitignored local PDF/text paths in provenance.file_path exist on disk.",
    )
    args = parser.parse_args(argv)
    summary = merge_curation_outputs(verify_local_files=args.verify_local_files)
    print(json.dumps(summary, indent=2))
    return 1 if summary["invalid_files"] else 0


if __name__ == "__main__":
    sys.exit(main())
