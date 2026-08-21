"""Dataset discovery endpoint.

Reports every configured dataset, whether its files are actually present, and -
when they are not - the exact command or URL needed to set it up. No dataset is
bundled or downloaded automatically.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.schemas import DatasetResponse, DatasetsResponse
from app.state import AppState, get_state
from datasets import available_datasets

router = APIRouter(prefix="/api", tags=["datasets"])


@router.get(
    "/datasets",
    response_model=DatasetsResponse,
    summary="Configured datasets and their availability",
    description=(
        "Datasets are never redistributed with this repository. Each entry shows "
        "its license, source URL, and whether the configured root exists on this "
        "machine. `samples` lists bundled synthetic media usable immediately."
    ),
)
async def list_datasets(state: AppState = Depends(get_state)) -> DatasetsResponse:
    root = state.settings.dataset_path
    entries = available_datasets(dataset_root=root)

    return DatasetsResponse(
        dataset_root=str(root),
        datasets=[
            DatasetResponse(
                name=entry["name"],
                adapter=entry["adapter"],
                available=entry["available"],
                root=entry["root"],
                license=entry["license"],
                url=entry["url"],
                splits=entry["splits"],
                supports=entry["supports"],
                setup_hint=entry["setup_hint"],
            )
            for entry in entries
        ],
        samples=state.sample_files(),
    )
