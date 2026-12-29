import pytest

from pipeline.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    """One Spark session for the whole test run, because starting it is slow."""
    session = get_spark("tests")
    yield session
    session.stop()
