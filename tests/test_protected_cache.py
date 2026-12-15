from regional import Plan, contains
from test_robustness import block, setup, submit


def test_full_rescan_preserves_protected_label_identity_in_regional_cache():
    manager, before = setup()
    label_bounds = (50, 103, 72, 18)
    value_bounds = (146, 103, 200, 18)

    def fields():
        return block("API_KEY:", label_bounds), block("Synthetic-Local-Key-A1", value_bounds)

    assert submit(manager, before, 1, fields())
    assert submit(manager, before, 2, fields(), plan=Plan(None, "periodic"))
    approved = manager.output()

    after = before.copy()
    after[76:80, 60:202] = 75
    plan = manager.plan(after)
    assert plan.regions and any(contains(region, value_bounds) for region in plan.regions)
    misread = block("API_KFY:", label_bounds)
    assert not submit(manager, after, 3, (misread, fields()[1]), plan=plan)
    assert manager.output().frame_id == approved.frame_id
