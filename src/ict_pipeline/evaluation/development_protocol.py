"""Pin the existing group assignment and record actual model exposure."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ..data.prepared_dataset import PreparedDataset
from ..data.object_dataset import ObjectSample
from ..models.contracts import TrainingError
from ..workspace import digest_json, fingerprint_path
from .prepared_population import DEVELOPMENT_ROLES, PARTITION, Role, group_role


@dataclass(frozen=True)
class DevelopmentProtocol:
    record: dict

    @classmethod
    def build(cls, dataset: PreparedDataset) -> "DevelopmentProtocol":
        images = Counter()
        assignments = {}
        for rows in dataset._images.values():
            row = rows[0]
            role = cls.role(row)
            if assignments.setdefault(row.group_id, role) != role:
                raise TrainingError("A prepared group crosses development roles.")
            images[role] += 1
        groups = Counter(assignments.values())
        roles = ("train", *DEVELOPMENT_ROLES)
        body = {
            "schema_version": 1, "dataset_identity": dataset.identity,
            "assignment_policy": PARTITION, "seed": None,
            "group_assignment_fingerprint": digest_json(sorted(assignments.items())),
            "roles": {str(role): {"source_images": images[role], "groups": groups[role]} for role in roles},
            "research_only": True,
        }
        return cls({**body, "identity": digest_json(body)})

    @classmethod
    def verify(cls, dataset: PreparedDataset, expected: str | None) -> "DevelopmentProtocol | None":
        if expected is None:
            return None
        protocol = cls.build(dataset)
        if protocol.record["identity"] != expected:
            raise TrainingError("Development Protocol identity does not match the PreparedDataset and assignment policy.")
        return protocol

    @staticmethod
    def role(source: ObjectSample) -> str:
        return "train" if source.draft_split == "train" else group_role(source.group_id)

    @staticmethod
    def selects(source: ObjectSample) -> bool:
        return DevelopmentProtocol.role(source) == Role.SELECTION

    def exposure(self, train: Iterable[ObjectSample], selection: Iterable[ObjectSample], eligibility: str) -> dict:
        train = tuple(train)
        selection = tuple(selection)
        if (not train or not selection or any(row.draft_split != "train" for row in train)
                or any(not self.selects(row) for row in selection)):
            raise TrainingError("Protocol training requires eligible Train and Selection rows in their reserved roles.")
        return {"protocol": self.record, "eligibility": eligibility, "train": exposure_record(train),
                "selection": exposure_record(selection)}


def exposure_record(rows: Iterable[ObjectSample]) -> dict:
    rows = tuple(rows)
    groups = sorted({row.group_id for row in rows})
    items = sorted([row.object_id, row.image_id, row.group_id] for row in rows)
    return {"objects": len(rows), "source_images": len({row.image_id for row in rows}), "groups": len(groups),
            "fingerprint": digest_json(items), "group_fingerprint": digest_json(groups)}


def protocol_code() -> dict:
    root = Path(__file__).parents[1]
    paths = ("evaluation/development_protocol.py", "evaluation/prepared_population.py")
    return {name: fingerprint_path(root / name) for name in paths}


def verify_resume_protocol(contract: dict, expected: str | None) -> None:
    saved = contract.get("development")
    if (saved["protocol"]["identity"] if saved else None) != expected:
        raise TrainingError("Resume requires the source run's Development Protocol identity and exposure.")


def verify_resume_exposure(contract: dict, development: dict | None) -> None:
    if contract.get("development") != development:
        raise TrainingError("Resume requires the original Train and Selection populations and eligibility policy.")


# Step 4 code fingerprints. A legacy resume keeps its original embedded contract
# only when the rest of the regenerated training contract matches exactly.
STEP4_CODE = {
    "data/prepared_dataset.py": ("8a74c8eacee09442114a962b29d8eebe75266dd7c76588cf88de1bb4d2e0f1ae", "63f1bf09870464358c452c3a69ce190ec150f54f79446faee4563ab90be0c3ea", "67a586af3ca836ad9e36bcdc249b45ef50bb750fa116b6e58301bd9896bc283f"),
    'models/roi/training.py': ('57b3d0c9c27e019f934cf66a919d610197ba294ded33a7aad7e3e8211631f7ea', 'ed13872cf05c427c4bc33d538ba0acf191d46b89dcfcc4132b1ac827118f5776'),
    'models/detection/training.py': ('7b71268952ff3de07e9600eb8fce0efb010beef18ed4fc6442ef34f6a1b3dfa3', 'eca1b363db0d54ecfadd7641d8a0676a291d9aca350bf1c22ecf39ee833bfea0'),
    'models/detection/data.py': ('b055e65d154a4be25644338556d249a056677eb37587be015ccaa91b0d140231', '0700a721a20aaede6017d29f063f8ff78851c5730dce5922549ad24e51124f5f'),
    'models/anomaly/training.py': ('7959f132f17b06d4e2304bdd556d664cc0ebaf374af2f598e14407e3749d05ca', '016aa347c855babecd36b0bfd4c2786fa537e1f3410199d3a9deb91a1f0c43d1'),
    'models/anomaly/data.py': ('a7bdad4f7fe6e501298bbe8080cecccc38f8eacb021d57f272e46870d2129aee', 'ce3dedcf15375b25d9e560cc9f0ec37dd8646aa52e37ad88297a8bd0e5ba907e'),
    "models/anomaly/adapter.py": (
        "13a027c8795636c5633c54846561696b02f4e5bbd286ba07e0aab60828e65229",
        "8bf9e0005f69eeb4803bde5f757e49c24d882cfbe1eb2716e0920d2173df6448",
    ),
    "models/detection/rf_detr.py": (
        "db85b95cfc924ba4e1842e36cf90d3c2c5b45318d9b5ca70cf42297e95b1dd0d",
        "bc1389b51b10c89a3db5eb3127a7362098741f3283a4a342640fc2d7457d807e",
        "6854d379c15934825ce11ec6fafe06e74dce37938a8eff9fff10e19f4d2d2a63",
    ),
    "models/detection/yolo26.py": (
        "7ac4babace5557708f97f286e642b6e0653142680bcc9a1713cb732033beca7b",
        "8d083890eda6cf82387498f02cd57acd2fcb64ccb8c3f72bc9e5d985d8944afd",
        "109aa327c6b8eb0300c287285fbc18349cdd34ca5a248cba6e96a68d9497f5e0",
    ),
}

# The Step 4 working tree also used mixed/newline-preserving checkouts.
STEP4_CHECKOUT_CODE = {
    "models/detection/training.py": "d657e21184a2876d9980ffee6ba5bd3491ae878d7cd6e4145c41cc8c01211d4d",
    "models/detection/data.py": "9c0011f26e6cb806ee204a08a3978dd186656db17997bcbb65e1d70215a9fc71",
    "models/anomaly/training.py": "785da20ccaa033e85e1cba429e8510b899c15c439ffa4739db331aed59dfd963",
    "models/anomaly/data.py": "787d40d3aa15c64cc5e49ec690e4ed9483cbc75079d3b32e9baec917f3fef615",
}


def legacy_resume(current: dict, saved: dict) -> dict:
    if "development" in current or "development" in saved:
        return current
    code = current["code"].copy()
    for path, allowed in STEP4_CODE.items():
        if path in code and saved["code"].get(path) in (*allowed, STEP4_CHECKOUT_CODE.get(path, "")):
            code[path] = saved["code"][path]
    return {**current, "code": code}
