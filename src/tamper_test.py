#!/usr/bin/env python3
"""18 independent tamper-rejection tests for PC-000405 verification package.

Copies the verified repository outputs into an isolated temp directory, mutates
one invariant per test (hash, theorem proof value, Arb interval, C++ output,
errata ledger, passivity flag, benchmark bound, manifest entry, path leak, etc.),
and asserts that the validator rejects EVERY single tamper cleanly.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_strict_json(path: Path) -> dict:
    def _reject_const(c: str) -> None:
        raise ValueError(f"non-RFC-8259 constant {c}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def validate_repo(root: Path) -> tuple[bool, str]:
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return False, "missing manifest.json"
    try:
        manifest = _load_strict_json(manifest_path)
    except Exception as exc:
        return False, f"bad manifest json: {exc}"
    files = manifest.get("files", {})
    if len(files) < 10:
        return False, "manifest too small"
    for rel, expected in files.items():
        fp = root / rel
        if not fp.exists():
            return False, f"missing tracked file {rel}"
        if sha256_file(fp) != expected:
            return False, f"hash mismatch {rel}"

    # Check symbolic results invariants
    try:
        sym = _load_strict_json(root / "data" / "symbolic_results.json")
        arb_d = _load_strict_json(root / "data" / "arb_results.json")
        sol = _load_strict_json(root / "data" / "solver_results.json")
        err = _load_strict_json(root / "data" / "errata_ledger.json")
    except Exception as exc:
        return False, f"invalid data json: {exc}"
    if not sym["theorem_1"]["limit_s_to_0_plus_matches_5835_eta0"]:
        return False, "thm1 5835 check false"
    if sym["theorem_1"]["void_multipole_dispersion"]["l=1"]["a_crit_over_lTF_einf1"] != "sqrt(6)":
        return False, "thm1 a_crit wrong"
    if sym["theorem_3"]["sum_rule_V_min_spherical_void"] != "4*pi*d**3":
        return False, "thm3 sum rule wrong"
    if sym["theorem_3"]["sum_rule_V_min_mim_gap"] != "8*pi*d**3/zeta(3)":
        return False, "thm3 MIM sum rule wrong"
    if sym["theorem_3"].get("sum_rule_mim_image_factor") != "zeta(3)":
        return False, "thm3 MIM image factor wrong"
    if not sym["theorem_3"]["drude_void_exact_saturation"]:
        return False, "thm3 saturation false"
    if sym["theorem_4"]["multipole_table"][0]["ratio_V_eff_over_V_R4"] != "15/2":
        return False, "thm4 l=1 ratio wrong"

    # Check arb results invariants
    rho_star = float(arb_d["void_minima"]["universal_einf1_rho_star"])
    v_min_r = float(arb_d["void_minima"]["universal_einf1_V_eff_min_over_lTF3"])
    if not (3.0 < rho_star < 3.3):
        return False, "arb rho_star out of certified bounds"
    if not (1670.0 < v_min_r < 1685.0):
        return False, "arb v_min_ratio out of certified bounds"
    if not arb_d["void_minima"]["check_5835_reported_0p25455"].startswith("0.25455"):
        return False, "arb #5835 check mismatch"
    neg_pass = [r["passive"] for r in arb_d["feibelman_passivity_and_mim"]["passivity_checks"] if "negIm" in r["case"]]
    if not neg_pass or any(neg_pass):
        return False, "arb negIm passivity flag wrong"
    bms = arb_d["em_sumrule_and_passivity_bounds"]["published_benchmarks"]
    non_cl = [b for b in bms if "classical" not in b["benchmark"]]
    if not all(b["above_V_hdm_lTF"] for b in non_cl):
        return False, "arb benchmark failed HDM bound"
    if not all(r["newton_converged"] for r in arb_d["feibelman_passivity_and_mim"]["mim_gap_plasmon_2eV"]):
        return False, "arb MIM Newton failed to converge"

    # Check C++ solver invariants
    if sol["lmax"] != 40:
        return False, "solver lmax wrong"
    if not (sol["drude_sphere_l1_rel_err"] < 1e-4):
        return False, "solver LRA exact check failed"
    if len(sol["qnm_sphere_sweep"]) != 48:
        return False, "solver sweep size wrong"

    # Check manual errata notes schema (must not claim programmatic source-quote verification)
    if (
        err.get("manual_reading_entries") != 14
        or err.get("total_errata") != 14
        or err.get("math_checked_count") != 7
        or err.get("source_quotes_programmatically_verified") != 0
    ):
        return False, "errata schema counts mismatch"
    if any(("verified" in e) or (e.get("source_text_checked_by_script") is not False) for e in err.get("errata", [])):
        return False, "errata carries fabricated source-verification flag"
    if len(err["major_errata"]) != 5:
        return False, "errata major count mismatch"

    # Check zero local path leaks and zero pyc files
    leak_pat = re.compile(r"(/pscratch/|/global/homes/|/global/cfs/|xhuang6@|ghp_|github_pat_)")
    for p in root.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            if p.suffix == ".pyc" or "__pycache__" in p.parts:
                return False, f"pyc present: {p}"
            if p.name in {"verify.sh", "tamper_test.py"}:
                continue
            if p.suffix in {".md", ".py", ".cpp", ".sh", ".json", ".txt", ".jsonl"}:
                if leak_pat.search(p.read_text(encoding="utf-8", errors="ignore")):
                    return False, f"leak hit in {p}"
    return True, "OK"


def run_tamper_tests(repo_root: Path) -> None:
    ok, msg = validate_repo(repo_root)
    assert ok, f"Baseline validation failed: {msg}"

    tests: list[tuple[str, callable]] = []

    def make_json_mutator(rel: str, fn):
        def mutate(d: Path):
            fp = d / rel
            obj = json.loads(fp.read_text(encoding="utf-8"))
            fn(obj)
            fp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
            # Intentionally test BOTH with and without updating manifest!
        return mutate

    def mutate_and_rehash(rel: str, fn):
        def mutate(d: Path):
            fp = d / rel
            obj = json.loads(fp.read_text(encoding="utf-8"))
            fn(obj)
            fp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
            mp = d / "manifest.json"
            m = json.loads(mp.read_text(encoding="utf-8"))
            if rel in m["files"]:
                m["files"][rel] = sha256_file(fp)
            mp.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        return mutate

    tests.append(("T01_missing_manifest", lambda d: (d / "manifest.json").unlink()))
    tests.append(("T02_corrupt_manifest_json", lambda d: (d / "manifest.json").write_text("{bad")))
    tests.append(("T03_deleted_tracked_file", lambda d: (d / "proof.md").unlink()))
    tests.append(("T04_tampered_proof_hash", lambda d: (d / "proof.md").write_text("tampered\n")))
    tests.append(("T05_tampered_symbolic_hash", make_json_mutator("data/symbolic_results.json", lambda o: o["theorem_1"].update({"limit_s_to_0_plus_matches_5835_eta0": False}))))
    tests.append(("T06_thm1_acrit_rehashed", mutate_and_rehash("data/symbolic_results.json", lambda o: o["theorem_1"]["void_multipole_dispersion"]["l=1"].update({"a_crit_over_lTF_einf1": "sqrt(5)"}))))
    tests.append(("T07_thm3_sumrule_rehashed", mutate_and_rehash("data/symbolic_results.json", lambda o: o["theorem_3"].update({"sum_rule_V_min_spherical_void": "2*pi*d**3"}))))
    tests.append(("T08_thm4_ratio_rehashed", mutate_and_rehash("data/symbolic_results.json", lambda o: o["theorem_4"]["multipole_table"][0].update({"ratio_V_eff_over_V_R4": "15"}))))
    tests.append(("T09_arb_rhostar_rehashed", mutate_and_rehash("data/arb_results.json", lambda o: o["void_minima"].update({"universal_einf1_rho_star": "2.100"}))))
    tests.append(("T10_arb_vmin_rehashed", mutate_and_rehash("data/arb_results.json", lambda o: o["void_minima"].update({"universal_einf1_V_eff_min_over_lTF3": "999.0"}))))
    tests.append(("T11_arb_passivity_rehashed", mutate_and_rehash("data/arb_results.json", lambda o: o["feibelman_passivity_and_mim"]["passivity_checks"][3].update({"passive": True}))))
    tests.append(("T12_arb_5835_rehashed", mutate_and_rehash("data/arb_results.json", lambda o: o["void_minima"].update({"check_5835_reported_0p25455": "0.12345"}))))
    tests.append(("T13_solver_relerr_rehashed", mutate_and_rehash("data/solver_results.json", lambda o: o.update({"drude_sphere_l1_rel_err": 0.5}))))
    tests.append(("T14_errata_count_rehashed", mutate_and_rehash("data/errata_ledger.json", lambda o: o.update({"manual_reading_entries": 13}))))
    tests.append(("T15_pyc_injected", lambda d: (d / "src" / "evil.pyc").write_bytes(b"pyc")))
    tests.append(("T16_path_leak_injected", lambda d: (d / "extra_leak.txt").write_text("/pscratch/sd/x/secret\n")))
    tests.append(("T17_thm3_mim_sumrule_rehashed", mutate_and_rehash("data/symbolic_results.json", lambda o: o["theorem_3"].update({"sum_rule_V_min_mim_gap": "8*pi*d**3"}))))
    tests.append(("T18_errata_fake_verified_rehashed", mutate_and_rehash("data/errata_ledger.json", lambda o: o["errata"][0].update({"verified": True}))))

    rejected = 0
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as td:
            copy_dir = Path(td) / "repo"
            shutil.copytree(repo_root, copy_dir, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            fn(copy_dir)
            passed, reason = validate_repo(copy_dir)
            assert not passed, f"TAMPER TEST {name} FAILED TO REJECT!"
            rejected += 1
    print(f"TAMPER_TESTS_REJECTED={rejected}/{len(tests)}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    run_tamper_tests(repo_root)


if __name__ == "__main__":
    main()
