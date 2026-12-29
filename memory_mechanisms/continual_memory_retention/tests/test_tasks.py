from __future__ import annotations

import numpy as np
import pytest
import torch
import yaml
from continual_memory_retention.metrics import panel_a_metrics
from continual_memory_retention.tasks import (
    PanelAGenerator,
    PanelBGenerator,
    build_panel_a_sequence,
    build_token_inputs,
    make_basis,
)


def test_basis_is_orthonormal_and_fully_orthogonal() -> None:
    basis = make_basis(d=64, n_keys=44, n_values=16, seed=12345)
    stacked = torch.cat(
        [basis.key_basis, basis.value_basis, basis.role_write.unsqueeze(0), basis.role_query.unsqueeze(0)], dim=0
    )
    assert stacked.shape == (62, 64)
    gram = stacked @ stacked.T
    assert torch.allclose(gram, torch.eye(62), atol=1e-5, rtol=0)
    assert torch.allclose(basis.role_write.norm(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(basis.role_query.norm(), torch.tensor(1.0), atol=1e-6)

    with pytest.raises(ValueError):
        make_basis(d=64, n_keys=47, n_values=16, seed=12345)
    with pytest.raises(ValueError):
        make_basis(d=64, n_keys=4, n_values=1, seed=12345)
    with pytest.raises(ValueError):
        make_basis(d=0, n_keys=1, n_values=2, seed=12345)


def test_token_inputs_encode_write_and_query_roles() -> None:
    basis = make_basis(d=16, n_keys=6, n_values=4, seed=12345)
    key_ids = torch.tensor([[0, 1, 2]])
    value_ids = torch.tensor([[3, 0, 1]])
    is_query = torch.tensor([[False, True, False]])
    inputs = build_token_inputs(basis, key_ids, value_ids, is_query)
    assert inputs.shape == (1, 3, 16)
    assert torch.allclose(inputs[0, 0], basis.key_basis[0] + basis.value_basis[3] + basis.role_write, atol=1e-6)
    assert torch.allclose(inputs[0, 1], basis.key_basis[1] + basis.role_query, atol=1e-6)


def test_config_geometries_fit_in_basis_dimension(study_dir) -> None:
    for name, expected_slots_a, expected_slots_b in (("smoke.yaml", 12, 10), ("full.yaml", 62, 46)):
        config = yaml.safe_load((study_dir / "configs" / name).read_text(encoding="utf-8"))
        d = int(config["d"])
        a = config["panel_a"]
        b = config["panel_b"]
        gen_a = PanelAGenerator(
            a["C"], a["M"], a["n_q"], a["K_shared"], a["K_priv"], a["V_val"]
        )
        gen_b = PanelBGenerator(b["C_w"], b["K_task"], b["M_b"], b["n_qb"], b["V_val"])
        slots_a = gen_a.n_keys + int(a["V_val"]) + 2
        slots_b = gen_b.n_keys + int(b["V_val"]) + 2
        assert slots_a == expected_slots_a <= d
        assert slots_b == expected_slots_b <= d
        make_basis(d, gen_a.n_keys, int(a["V_val"]), seed=int(a["basis_seed"]))
        make_basis(d, gen_b.n_keys, int(b["V_val"]), seed=int(b["basis_seed"]))
        assert gen_a.seq_len == int(a["C"]) * (int(a["M"]) + int(a["n_q"]))
        assert gen_b.seq_len == int(b["M_b"]) + int(b["n_qb"])


def test_panel_a_hand_built_latest_value_age_and_stale_logic() -> None:
    # C=4, M=1, n_q=1, K_shared=1 (key 0), K_priv=1 (private key of block c is 1 + c).
    writes = [
        [(0, 1)],  # block 0: shared key 0 -> class 1
        [(2, 0)],  # block 1: private key of block 1 -> class 0
        [(0, 2)],  # block 2: shared key 0 overwritten -> class 2
        [(4, 3)],  # block 3: private key of block 3 -> class 3
    ]
    queries = [[0], [0], [0], [0]]
    batch = build_panel_a_sequence(writes, queries, k_shared=1, k_priv=1, n_values=4)
    assert batch.key_ids.shape == (1, 8)
    assert batch.is_query.tolist() == [[False, True, False, True, False, True, False, True]]
    assert batch.targets[0].tolist() == [-100, 1, -100, 1, -100, 2, -100, 2]
    assert batch.age[0].tolist() == [-1, 0, -1, 1, -1, 0, -1, 1]
    assert batch.untouched[0].tolist() == [False, True, False, True, False, False, False, False]
    assert batch.multiwrite[0].tolist() == [False, False, False, False, False, True, False, True]
    assert batch.prev_class[0].tolist() == [-1, -1, -1, -1, -1, 1, -1, 1]
    # Write positions never carry targets or age metadata.
    assert (batch.targets[0, ~batch.is_query[0]] == -100).all()
    assert (batch.age[0, ~batch.is_query[0]] == -1).all()

    # Query in block 1 sees the value from block 0 (age 1, untouched); query in
    # block 3 sees the block-2 overwrite (age 1, multi-write, previous class 1).
    metrics = panel_a_metrics(
        pred=np.array([[0, 1, 0, 1, 0, 2, 0, 1]]),
        targets=batch.targets,
        is_query=batch.is_query,
        untouched=batch.untouched,
        multiwrite=batch.multiwrite,
        prev_class=batch.prev_class,
    )
    assert metrics["n_queries"] == 4
    assert metrics["latest_value_accuracy"] == pytest.approx(0.75)
    assert metrics["n_non_overwritten"] == 2
    assert metrics["accuracy_on_non_overwritten_keys"] == pytest.approx(1.0)
    # At position 5 prediction 2 is correct; position 7 prediction 1 equals prev_class.
    assert metrics["n_multiwrite_candidates"] == 2
    assert metrics["stale_read_rate_on_multiwrite_keys"] == pytest.approx(0.5)


def test_panel_a_stale_read_excludes_same_class_overwrites() -> None:
    writes = [[(0, 1)], [(0, 1)]]  # overwrite keeps the same class
    queries = [[0], [0]]
    batch = build_panel_a_sequence(writes, queries, k_shared=1, k_priv=1, n_values=3)
    assert batch.multiwrite[0].tolist() == [False, False, False, True]
    assert batch.prev_class[0].tolist() == [-1, -1, -1, 1]
    metrics = panel_a_metrics(
        pred=np.array([[0, 1, 0, 1]]),
        targets=batch.targets,
        is_query=batch.is_query,
        untouched=batch.untouched,
        multiwrite=batch.multiwrite,
        prev_class=batch.prev_class,
    )
    assert metrics["n_multiwrite_candidates"] == 0
    assert np.isnan(metrics["stale_read_rate_on_multiwrite_keys"])
    assert metrics["latest_value_accuracy"] == pytest.approx(1.0)


def test_panel_a_generator_shapes_overlaps_and_invariants() -> None:
    gen = PanelAGenerator(C=6, M=6, n_q=12, K_shared=8, K_priv=6, V_val=16)
    assert gen.n_keys == 44
    assert gen.seq_len == 108
    assert [gen.m_shared(x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)] == [0, 2, 3, 5, 6]
    for bad in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            gen.m_shared(bad)
    rng = np.random.default_rng(0)
    batch0 = gen.sample_batch(4, 0.0, rng)
    assert batch0.key_ids.shape == (4, 108)
    q0 = batch0.is_query
    assert int(q0.sum()) == 4 * 6 * 12
    assert int((q0 & batch0.untouched).sum()) == int(q0.sum())
    assert int((q0 & batch0.multiwrite).sum()) == 0
    assert batch0.key_ids[q0].min() >= 8  # overlap 0 uses only private keys
    assert batch0.age[q0].min() == 0 and batch0.age[q0].max() == 5
    assert (batch0.targets[~q0] == -100).all()

    batch1 = gen.sample_batch(4, 1.0, rng)
    assert batch1.key_ids.max() < 8  # overlap 1 uses only shared keys
    q1 = batch1.is_query
    assert int((q1 & batch1.multiwrite).sum()) > 0
    assert int((q1 & batch1.untouched).sum()) > 0
    # Every query target agrees with the latest prior write of its key in that row.
    for row in range(4):
        last: dict[int, int] = {}
        for pos in range(108):
            key = int(batch1.key_ids[row, pos])
            if batch1.is_query[row, pos]:
                assert int(batch1.targets[row, pos]) == last[key]
            else:
                last[key] = int(batch1.value_ids[row, pos])

    with pytest.raises(ValueError):
        PanelAGenerator(C=1, M=3, n_q=1, K_shared=2, K_priv=3, V_val=4)
    with pytest.raises(ValueError):
        PanelAGenerator(C=1, M=1, n_q=1, K_shared=2, K_priv=2, V_val=1)
    with pytest.raises(ValueError):
        gen.sample_batch(2, 1.2, rng)
    with pytest.raises(ValueError):
        build_panel_a_sequence([[(-1, 0)]], [[0]], k_shared=1, k_priv=1, n_values=2)
    with pytest.raises(ValueError):
        build_panel_a_sequence([[(0, 0)]], [[1]], k_shared=1, k_priv=1, n_values=2)


def test_panel_b_generator_disjoint_keys_and_fixed_mappings() -> None:
    gen = PanelBGenerator(C_w=6, K_task=6, M_b=4, n_qb=8, V_val=8)
    assert gen.n_keys == 36
    assert gen.seq_len == 12
    mappings = gen.make_mappings(seed=3000)
    assert mappings.shape == (6, 6)
    assert mappings.min() >= 0 and mappings.max() < 8
    assert np.array_equal(mappings, gen.make_mappings(seed=3000))

    rng = np.random.default_rng(1)
    for task in range(6):
        batch = gen.sample_batch(task, 16, mappings[task], rng)
        assert batch.key_ids.shape == (16, 12)
        assert batch.is_query[:, :4].sum() == 0 and batch.is_query[:, 4:].all()
        assert (batch.targets[:, :4] == -100).all()
        low, high = task * 6, (task + 1) * 6
        assert batch.key_ids.min() >= low and batch.key_ids.max() < high
        assert batch.key_ids[:, :4].min() >= low
        for row in range(16):
            written = {int(k) for k in batch.key_ids[row, :4]}
            assert len(written) == 4
            for pos in range(4, 12):
                key = int(batch.key_ids[row, pos])
                assert key in written
                assert int(batch.targets[row, pos]) == int(mappings[task, key - low])
            for pos in range(4):
                key = int(batch.key_ids[row, pos])
                assert int(batch.value_ids[row, pos]) == int(mappings[task, key - low])

    with pytest.raises(ValueError):
        PanelBGenerator(C_w=1, K_task=2, M_b=3, n_qb=1, V_val=4)
    with pytest.raises(ValueError):
        PanelBGenerator(C_w=1, K_task=2, M_b=1, n_qb=1, V_val=1)
    with pytest.raises(ValueError):
        gen.sample_batch(6, 4, mappings[0], rng)
    with pytest.raises(ValueError):
        gen.sample_batch(0, 4, mappings[0][:4], rng)
