"""Heritage categories used by the detector, the dataset, and the size prior.

Widths are order-of-magnitude priors for monocular ranging in simulation.
They are not catalogue measurements of any particular artifact.
"""

from __future__ import annotations

from heritage_uav.types import ClassSpec

TAXONOMY: tuple[ClassSpec, ...] = (
    ClassSpec(0, "bronze_vessel", 0.28, 0.36, hue=12, note="ritual bronze, frontal width prior"),
    ClassSpec(1, "ceramic_vessel", 0.22, 0.30, hue=100, note="porcelain body, frontal width prior"),
    ClassSpec(2, "stone_statue", 0.55, 1.20, hue=130, note="standing figure, frontal width prior"),
    ClassSpec(3, "mural_region", 0.90, 0.70, hue=45, note="painted wall patch, frontal width prior"),
    ClassSpec(4, "architectural_member", 0.70, 0.70, hue=70, note="bracket or column segment"),
    ClassSpec(5, "stone_inscription", 0.60, 0.45, hue=160, note="stele face, frontal width prior"),
)


def by_id(class_id: int) -> ClassSpec:
    for spec in TAXONOMY:
        if spec.class_id == class_id:
            return spec
    raise KeyError(class_id)


def names() -> list[str]:
    return [spec.name for spec in TAXONOMY]
