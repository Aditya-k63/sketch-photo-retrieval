from sketch2photo import paths


def test_project_dirs_exist() -> None:
    for directory in (
        paths.DATA_DIR,
        paths.ARTIFACTS_DIR,
        paths.CONFIGS_DIR,
    ):
        assert directory.is_dir(), f"missing directory: {directory}"


def test_project_root_points_at_repo() -> None:
    assert (paths.PROJECT_ROOT / "pyproject.toml").is_file()
