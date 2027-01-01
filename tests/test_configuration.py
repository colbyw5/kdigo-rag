"""Unit tests for Configuration.from_runnable_config()."""

from kdigo_guideline_rag.configuration import GUIDELINE_FILTER_MAP, Configuration


def test_defaults_with_no_config():
    cfg = Configuration.from_runnable_config(None)
    assert cfg.guideline_filter == "all"
    assert cfg.clinical_focus == "kidney"


def test_reads_known_fields():
    config = {"configurable": {"guideline_filter": "ckd_only", "clinical_focus": "kidney"}}
    cfg = Configuration.from_runnable_config(config)
    assert cfg.guideline_filter == "ckd_only"


def test_ignores_platform_injected_unknown_keys():
    """LangGraph Platform injects extra configurable keys (e.g. thread_id,
    user_id) that aren't part of Configuration -- constructing the dataclass
    must not blow up on them.
    """
    config = {"configurable": {"thread_id": "abc-123", "user_id": "u1", "guideline_filter": "aki_only"}}
    cfg = Configuration.from_runnable_config(config)
    assert cfg.guideline_filter == "aki_only"


def test_guideline_filter_map_covers_every_non_all_option():
    filter_values = set(Configuration.__dataclass_fields__["guideline_filter"].type.__args__)
    assert filter_values - {"all"} == set(GUIDELINE_FILTER_MAP.keys())


def test_the_eval_measures_the_apps_retrieval_depth() -> None:
    """The eval must measure the depth the app uses, or its numbers describe another system."""
    import inspect

    from kdigo_guideline_rag.eval import retrieval, runner

    app_k = Configuration().retrieve_k
    assert app_k == 5
    assert runner.DEFAULT_K == app_k
    assert inspect.signature(runner.run_eval).parameters["retrieve_k"].default == app_k
    assert inspect.signature(retrieval.run_retrieval_eval).parameters["k"].default == app_k
