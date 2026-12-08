"""Canonical sub-project registry (Single Source of Truth) for DS_LAB."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubProject:
    """Metadata and standardized deliverable paths for one DS_LAB sub-project."""

    project_id: str
    slug: str
    title: str
    domain: str
    cycles: str
    notebook: str
    model_name: str
    dataset_csv: str | None
    docs_readme: str
    presentation: str
    spec_file: str
    audit_report: str
    final_report: str
    figures_dir: str
    mirror_dir: str | None

    @property
    def model_path(self) -> str:
        """Relative path to the exported joblib artifact."""
        return f"models/{self.model_name}.joblib"

    @property
    def dataset_path(self) -> str | None:
        """Relative path to the local CSV snapshot, or None for sklearn built-ins."""
        return f"data/{self.dataset_csv}" if self.dataset_csv else None


SUB_PROJECTS: tuple[SubProject, ...] = (
    SubProject(
        project_id="P1",
        slug="breast-cancer",
        title="Breast Cancer Wisconsin",
        domain="Médical / Imagerie cytologique",
        cycles="Cycle 1 : Clustering (DSO 1) · Cycle 2 : Classification binaire (DSO 2)",
        notebook="Breast_Cancer_Lab.ipynb",
        model_name="breast_cancer",
        dataset_csv=None,
        docs_readme="docs/breast-cancer/README.md",
        presentation="presentations/presentation_breast_cancer_crisp_dm.pptx",
        spec_file="docs/specs/prompt-breast-cancer.txt",
        audit_report="reports/audit/BREAST_CANCER_AUDIT_REPORT.md",
        final_report="reports/final/RAPPORT_BREAST_CANCER.md",
        figures_dir="reports/figures/breast_cancer",
        mirror_dir="breast-cancer",
    ),
    SubProject(
        project_id="P2",
        slug="e-commerce",
        title="E-commerce Behavior & Sales",
        domain="E-commerce / Comportement d'achat",
        cycles="Cycle 1 : Clustering (DSO 1) · Cycle 2 : Régression (DSO 4)",
        notebook="e-commerce.ipynb",
        model_name="ecommerce",
        dataset_csv="ecommerce_customer_behavior_dataset.csv",
        docs_readme="docs/e-commerce/README.md",
        presentation="presentations/presentation_ecommerce_crisp_dm.pptx",
        spec_file="docs/specs/prompt-e-commerce.txt",
        audit_report="reports/audit/ECOMMERCE_AUDIT_REPORT.md",
        final_report="reports/final/RAPPORT_ECOMMERCE.md",
        figures_dir="reports/figures/e_commerce",
        mirror_dir="e-commerce",
    ),
    SubProject(
        project_id="P3",
        slug="titanic",
        title="Titanic Survival",
        domain="Historique / Socio-démographie",
        cycles="Cycle 1 : Clustering (DSO 1) · Cycle 2 : Classification binaire (DSO 2)",
        notebook="Titanic_lab.ipynb",
        model_name="titanic",
        dataset_csv="titanic.csv",
        docs_readme="docs/titanic/README.md",
        presentation="presentations/presentation_titanic_crisp_dm.pptx",
        spec_file="docs/specs/prompt-titanic.txt",
        audit_report="reports/audit/TITANIC_AUDIT_REPORT.md",
        final_report="reports/final/RAPPORT_TITANIC.md",
        figures_dir="reports/figures/titanic",
        mirror_dir="titanic",
    ),
    SubProject(
        project_id="P4",
        slug="fifa22",
        title="FIFA 22 Player Segmentation",
        domain="Jeux vidéo / EA Sports Career Mode",
        cycles="Cycle 1 unique : Clustering (DSO 1)",
        notebook="TP-Segmentation-Etudiants_v2.ipynb",
        model_name="fifa22_segmentation",
        dataset_csv="players_22_modified.csv",
        docs_readme="docs/fifa22/README.md",
        presentation="presentations/presentation_fifa22_segmentation.pptx",
        spec_file="docs/specs/TP_Segmentation_v2.pdf",
        audit_report="reports/audit/FIFA22_AUDIT_REPORT.md",
        final_report="reports/final/RAPPORT_FIFA22.md",
        figures_dir="reports/figures/fifa22",
        mirror_dir="fifa22",
    ),
)

SUB_PROJECTS_BY_ID: dict[str, SubProject] = {p.project_id: p for p in SUB_PROJECTS}
SUB_PROJECTS_BY_SLUG: dict[str, SubProject] = {p.slug: p for p in SUB_PROJECTS}


def get_sub_project(identifier: str) -> SubProject:
    """Return a SubProject by its ID (`P1`..`P4`) or slug (`breast-cancer`, etc.)."""
    if identifier in SUB_PROJECTS_BY_ID:
        return SUB_PROJECTS_BY_ID[identifier]
    if identifier in SUB_PROJECTS_BY_SLUG:
        return SUB_PROJECTS_BY_SLUG[identifier]
    raise KeyError(f"Unknown DS_LAB sub-project: {identifier!r}")
