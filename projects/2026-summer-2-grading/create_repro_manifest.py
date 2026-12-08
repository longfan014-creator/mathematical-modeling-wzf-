"""Create the modeling reproducibility manifest with explicit JSON arguments."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]

sys.path.insert(0, str((WORKSPACE / ".agents" / "skills" / "math-modeling" / "references" / "roles" / "编程手" / "scripts")))
import repro_manifest


if __name__ == "__main__":
    sys.argv = [
        "repro_manifest.py",
        "--project-root", str(ROOT),
        "--input", str(ROOT / "summer study 2" / "附件1_交叉评分数据.csv"),
        "--seed", "20260803",
        "--parameters", '{"x":100,"y":8,"workload_cap":75,"scenario_z":3,"q2_search_range":"1..15","q3_method":"Huber robust alternating calibration"}',
        "--command", f'"{sys.executable}" "{ROOT / "run_modeling.py"}" --stage full',
        "--package", "run_modeling.py",
        "--runtime", "python",
        "--runtime-version", "3.12",
        "--dependencies", '{"numpy":"2.5.1","pandas":"3.0.5","matplotlib":"3.11.1","scipy":"1.18.0"}',
        "--output", str(ROOT / "results" / "repro_manifest.json"),
        "--overwrite",
    ]
    status = repro_manifest.main()
    if status:
        raise SystemExit(status)
    manifest_path = Path(str(ROOT / "results" / "repro_manifest.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_paths = [Path(str(ROOT / "run_modeling.py"))]
    artifact_paths.extend(sorted(Path(str(ROOT / "results")).glob("*.csv")))
    artifact_paths.extend([Path(str(ROOT / "results" / "summary.json"))])
    artifact_paths.extend(sorted(Path(str(ROOT / "figures")).glob("*.png")))
    manifest["artifact_sha256"] = {
        str(path.relative_to(Path(str(ROOT)))).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in artifact_paths
        if path.is_file()
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
