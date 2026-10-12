import mujoco

def mj_name(model, objtype, objid) -> str:
    try:
        return mujoco.mj_id2name(model, objtype, int(objid)) or ""
    except mujoco.Error:
        return ""

def geom_name(model, gid: int) -> str:
    return mj_name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)

def mat_name_for_geom(model, gid: int) -> str:
    mid = int(model.geom_matid[gid])
    if mid < 0:
        return ""
    return mj_name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mid)

def body_parent(model, bid: int) -> int:
    return int(model.body_parentid[bid])

###### Utils for deleting picked strawbs ######

def set_inactive_properties_recursive(model, body_id: int):
    start = model.body_geomadr[body_id]
    count = model.body_geomnum[body_id]
    for k in range(count):
        gid = start + k
        model.geom_group[gid] = 3
        model.geom_contype[gid] = 0
        model.geom_conaffinity[gid] = 0
        model.geom_rgba[gid, 3] = 0.0
    # recurse
    for child_id in range(model.nbody):
        if model.body_parentid[child_id] == body_id:
            set_inactive_properties_recursive(model, child_id)

def hide_fruit_by_instance(env, fruit_id: int):
    """
    Hide all geoms that belong to the fruit instance (uses env.fruit_instances[fruit_id]).
    """
    inst = env.fruit_instances.get(fruit_id, None)
    if not inst:
        return
    # Deactivate every indexed part of the fruit. The stem is usually an
    # ancestor of the fruit body, so recursing from the fruit body alone is
    # not sufficient to disable it.
    geom_ids = [
        *getattr(inst, "fruit_geoms", []),
        *getattr(inst, "calyx_geoms", []),
    ]
    if getattr(inst, "stem_geom", None) is not None:
        geom_ids.append(inst.stem_geom)
    for gid in geom_ids:
        gid = int(gid)
        env.model.geom_group[gid] = 3
        env.model.geom_contype[gid] = 0
        env.model.geom_conaffinity[gid] = 0
        env.model.geom_rgba[gid, 3] = 0.0
    # if you also want to nuke the whole body tree, you can find a body via the geom owner:
    # (optional safety — only if your assets are one-fruit-per-body subtrees)
    try:
        from mujoco import mjtObj, mj_id2name
        if inst.fruit_geoms:
            any_gid = int(inst.fruit_geoms[0])
            bid = int(env.model.geom_bodyid[any_gid])
            set_inactive_properties_recursive(env.model, bid)
    except Exception:
        pass

def apply_removal(env, idx: int):
    hide_fruit_by_instance(env, idx)
    if hasattr(env, "active_indices"):
        try:
            import numpy as _np
            env.active_indices = _np.delete(env.active_indices, _np.where(env.active_indices == idx))
        except Exception:
            pass
    if hasattr(env, "red_blocks") and (idx in env.red_blocks):
        env.red_blocks.remove(idx)

def snapshot_pending_removals(env) -> frozenset[int]:
    """Return the removals that were pending at the start of a transition."""
    return frozenset(getattr(env, "_pending_removals", {}))


def tick_removal_timers(env, pending_before) -> tuple[int, ...]:
    """Advance old timers once and apply any newly scheduled zero-delay removals."""
    pending = getattr(env, "_pending_removals", None)
    if not pending:
        return ()

    pending_before = frozenset(pending_before)
    for idx in pending_before:
        if idx in pending:
            pending[idx] -= 1

    # Old entries are due after the decrement above. New entries are due only
    # when they were scheduled with a non-positive delay.
    due = [idx for idx, timer in pending.items() if timer <= 0]
    for idx in due:
        apply_removal(env, idx)
        pending.pop(idx, None)
    return tuple(due)
