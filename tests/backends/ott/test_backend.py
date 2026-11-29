from typing import Optional, Tuple, Type, Union

import pytest

import jax
import jax.numpy as jnp
import numpy as np
from ott.geometry import costs
from ott.geometry.geometry import Geometry
from ott.geometry.low_rank import LRCGeometry
from ott.geometry.pointcloud import PointCloud
from ott.problems.linear.linear_problem import LinearProblem
from ott.problems.quadratic import quadratic_problem
from ott.problems.quadratic.quadratic_problem import QuadraticProblem
from ott.solvers.linear import solve as sinkhorn
from ott.solvers.linear.sinkhorn import Sinkhorn
from ott.solvers.linear.sinkhorn_lr import LRSinkhorn
from ott.solvers.quadratic.gromov_wasserstein import GromovWasserstein
from ott.solvers.quadratic.gromov_wasserstein_lr import LRGromovWasserstein

from moscot._types import ArrayLike, Device_t
from moscot.backends.ott import GWSolver, SinkhornSolver
from moscot.backends.ott._utils import InitializerResolver, alpha_to_fused_penalty
from moscot.backends.ott.output import GraphOTTOutput, OTTOutput
from moscot.base.output import BaseDiscreteSolverOutput, _mass_select_block
from moscot.base.solver import O, OTSolver
from moscot.utils.tagged_array import Tag, TaggedArray
from tests._utils import ATOL, RTOL, Geom_t
from tests.plotting.conftest import PlotTester, PlotTesterMeta


class TestSinkhorn:
    @pytest.mark.fast
    @pytest.mark.parametrize("jit", [False, True])
    @pytest.mark.parametrize("eps", [None, 1e-2, 1e-1])
    def test_matches_ott(self, x: Geom_t, eps: Optional[float], jit: bool):
        fn = jax.jit(sinkhorn) if jit else sinkhorn
        gt = fn(PointCloud(x, epsilon=eps))
        solver = SinkhornSolver(jit=jit)
        assert solver.xy is None
        assert isinstance(solver.solver, Sinkhorn)

        pred = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(x)) / len(x), xy=(x, x), epsilon=eps)

        assert solver.rank == -1
        assert not solver.is_low_rank
        assert isinstance(solver.xy, Geometry)
        assert pred.rank == -1
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("rank", [5, 10])
    @pytest.mark.parametrize("initializer", ["random", "rank2", "k-means"])
    def test_solver_rank(self, y: Geom_t, rank: Optional[int], initializer: str):
        eps = 1e-2
        default_gamma_lr_sinhorn = 500
        initializer = InitializerResolver.lr_from_str(initializer, rank=rank)
        lr_sinkhorn = LRSinkhorn(rank=rank, initializer=initializer, gamma=default_gamma_lr_sinhorn)
        problem = LinearProblem(PointCloud(y, epsilon=eps))
        gt = lr_sinkhorn(problem)

        solver = SinkhornSolver(rank=rank, initializer=initializer)
        assert solver.rank == rank
        assert solver.is_low_rank
        assert solver.xy is None
        assert isinstance(solver.solver, LRSinkhorn)

        pred = solver(a=jnp.ones(len(y)) / len(y), b=jnp.ones(len(y)) / len(y), xy=(y, y), epsilon=eps)

        assert isinstance(solver.xy, PointCloud)
        assert pred.rank == rank
        np.testing.assert_allclose(solver._problem.geom.cost_matrix, problem.geom.cost_matrix, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize(("rank", "cost_fn"), [(2, costs.Euclidean()), (3, costs.SqPNorm(p=1.5))])
    def test_geometry_rank(self, x: Geom_t, rank: int, cost_fn: costs.CostFn):
        eps = 0.05
        geom = PointCloud(x, epsilon=eps, cost_fn=cost_fn).to_LRCGeometry(rank=rank)
        problem = LinearProblem(geom)
        gt = Sinkhorn()(problem)

        solver = SinkhornSolver()
        assert not solver.is_low_rank

        pred = solver(
            a=jnp.ones(len(x)) / len(x),
            b=jnp.ones(len(x)) / len(x),
            xy=TaggedArray(x, cost=cost_fn),
            epsilon=eps,
            cost_matrix_rank=rank,
        )

        assert isinstance(solver.xy, LRCGeometry)
        np.testing.assert_allclose(solver._problem.geom.cost_matrix, problem.geom.cost_matrix, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)


class TestGW:
    @pytest.mark.parametrize("jit", [False, True])
    @pytest.mark.parametrize("eps", [5e-2, 1e-2, 1e-1])
    def test_matches_ott(self, x: Geom_t, y: Geom_t, eps: Optional[float], jit: bool):
        thresh = 1e-2
        pc_x, pc_y = PointCloud(x, epsilon=eps), PointCloud(y, epsilon=eps)
        prob = quadratic_problem.QuadraticProblem(pc_x, pc_y)
        sol = GromovWasserstein(epsilon=eps, threshold=thresh, linear_solver=Sinkhorn())
        solver = jax.jit(sol, static_argnames=["threshold", "epsilon"]) if jit else sol
        gt = solver(prob)

        solver = GWSolver(jit=jit, epsilon=eps, threshold=thresh)
        assert isinstance(solver.solver, GromovWasserstein)
        assert solver.x is None
        assert solver.y is None

        pred = solver(
            a=jnp.ones(len(x)) / len(x),
            b=jnp.ones(len(y)) / len(y),
            x=x,
            y=y,
            tags={"x": "point_cloud", "y": "point_cloud"},
            alpha=1.0,
        )

        assert solver.is_fused is False
        assert solver.rank == -1
        assert not solver.is_low_rank
        assert isinstance(solver.x, PointCloud)
        assert isinstance(solver.y, PointCloud)
        assert pred.rank == -1
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("eps", [5e-1, 1])
    def test_epsilon(self, x_cost: jnp.ndarray, y_cost: jnp.ndarray, eps: Optional[float]) -> None:
        thresh = 1e-3
        problem = QuadraticProblem(
            geom_xx=Geometry(cost_matrix=x_cost, epsilon=eps), geom_yy=Geometry(cost_matrix=y_cost, epsilon=eps)
        )
        gt = GromovWasserstein(epsilon=eps, threshold=thresh, linear_solver=Sinkhorn())(problem)
        solver = GWSolver(epsilon=eps, threshold=thresh)

        pred = solver(
            a=jnp.ones(len(x_cost)) / len(x_cost),
            b=jnp.ones(len(y_cost)) / len(y_cost),
            x=x_cost,
            y=y_cost,
            tags={"x": Tag.COST_MATRIX, "y": Tag.COST_MATRIX},
            alpha=1.0,
        )

        assert solver.is_fused is False
        assert pred.rank == -1
        assert solver.rank == -1
        assert isinstance(solver.x, Geometry)
        assert isinstance(solver.y, Geometry)
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("rank", [-1, 7])
    def test_solver_rank(self, x: Geom_t, y: Geom_t, rank: int) -> None:
        thresh, eps = 1e-2, 1e-2
        if rank > -1:
            initializer = InitializerResolver.lr_from_str("random", rank=rank)
            gt = LRGromovWasserstein(epsilon=eps, rank=rank, threshold=thresh, initializer=initializer)(
                QuadraticProblem(PointCloud(x, epsilon=eps), PointCloud(y, epsilon=eps))
            )

        else:
            gt = GromovWasserstein(epsilon=eps, threshold=thresh, linear_solver=Sinkhorn(threshold=thresh))(
                QuadraticProblem(PointCloud(x, epsilon=eps), PointCloud(y, epsilon=eps))
            )

        solver = GWSolver(rank=rank, epsilon=eps, threshold=thresh)
        pred = solver(
            a=jnp.ones(len(x)) / len(x),
            b=jnp.ones(len(y)) / len(y),
            x=x,
            y=y,
            tags={"x": "point_cloud", "y": "point_cloud"},
            alpha=1.0,
        )

        assert solver.is_fused is False
        assert solver.rank == rank
        assert pred.rank == rank
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)


class TestFGW:
    @pytest.mark.parametrize("alpha", [0.25, 0.75])
    @pytest.mark.parametrize("eps", [1e-2, 1e-1, 5e-1])
    def test_matches_ott(self, x: Geom_t, y: Geom_t, xy: Geom_t, eps: Optional[float], alpha: float) -> None:
        thresh = 1e-2
        xx, yy = xy

        ott_solver = GromovWasserstein(epsilon=eps, threshold=thresh, linear_solver=Sinkhorn())
        problem = quadratic_problem.QuadraticProblem(
            geom_xx=PointCloud(x, epsilon=eps),
            geom_yy=PointCloud(y, epsilon=eps),
            geom_xy=PointCloud(xx, yy, epsilon=eps),
            fused_penalty=alpha_to_fused_penalty(alpha),
        )
        gt = ott_solver(problem)

        solver = GWSolver(epsilon=eps, threshold=thresh)
        assert isinstance(solver.solver, GromovWasserstein)
        assert solver.xy is None

        pred = solver(
            a=jnp.ones(len(x)) / len(x),
            b=jnp.ones(len(y)) / len(y),
            x=x,
            y=y,
            xy=xy,
            alpha=alpha,
            tags={"x": "point_cloud", "y": "point_cloud", "xy": "point_cloud"},
        )

        assert solver.is_fused is True
        assert solver.rank == -1
        assert pred.rank == -1
        assert isinstance(solver.xy, PointCloud)
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)

    @pytest.mark.fast
    @pytest.mark.parametrize("alpha", [0.1, 0.9])
    def test_alpha(self, x: Geom_t, y: Geom_t, xy: Geom_t, alpha: float) -> None:
        thresh, eps = 5e-2, 1e-1
        xx, yy = xy

        ott_solver = GromovWasserstein(epsilon=eps, threshold=thresh, linear_solver=Sinkhorn())
        problem = quadratic_problem.QuadraticProblem(
            geom_xx=PointCloud(x, epsilon=eps),
            geom_yy=PointCloud(y, epsilon=eps),
            geom_xy=PointCloud(xx, yy, epsilon=eps),
            fused_penalty=alpha_to_fused_penalty(alpha),
        )
        gt = ott_solver(problem)

        solver = GWSolver(epsilon=eps, threshold=thresh)
        pred = solver(
            a=jnp.ones(len(x)) / len(x),
            b=jnp.ones(len(y)) / len(y),
            x=x,
            y=y,
            xy=xy,
            alpha=alpha,
            tags={"x": "point_cloud", "y": "point_cloud", "xy": "point_cloud"},
        )

        assert solver.is_fused is True
        assert not solver.is_low_rank
        assert pred.rank == -1
        assert not pred.is_low_rank
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)

    @pytest.mark.parametrize("eps", [1e-3, 5e-2])
    def test_epsilon(
        self, x_cost: jnp.ndarray, y_cost: jnp.ndarray, xy_cost: jnp.ndarray, eps: Optional[float]
    ) -> None:
        thresh, alpha = 5e-1, 0.66

        problem = QuadraticProblem(
            geom_xx=Geometry(cost_matrix=x_cost, epsilon=eps),
            geom_yy=Geometry(cost_matrix=y_cost, epsilon=eps),
            geom_xy=Geometry(cost_matrix=xy_cost, epsilon=eps),
            fused_penalty=alpha_to_fused_penalty(alpha),
        )
        gt = GromovWasserstein(epsilon=eps, threshold=thresh, linear_solver=Sinkhorn())(problem)

        solver = GWSolver(epsilon=eps, threshold=thresh)
        pred = solver(
            a=jnp.ones(len(x_cost)) / len(x_cost),
            b=jnp.ones(len(y_cost)) / len(y_cost),
            x=x_cost,
            y=y_cost,
            xy=xy_cost,
            alpha=alpha,
            tags={"x": Tag.COST_MATRIX, "y": Tag.COST_MATRIX, "xy": Tag.COST_MATRIX},
        )

        assert solver.is_fused is True
        assert pred.rank == -1
        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)


class TestScaleCost:
    @pytest.mark.parametrize("scale_cost", [1.0, 0.5, "mean", "max_cost", "max_norm", "max_bound"])
    def test_scale(self, x: Geom_t, scale_cost: Union[float, str]) -> None:
        eps = 1e-2
        gt = sinkhorn(PointCloud(x, epsilon=eps, scale_cost=scale_cost))

        solver = SinkhornSolver()
        pred = solver(
            a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(x)) / len(x), xy=(x, x), epsilon=eps, scale_cost=scale_cost
        )

        np.testing.assert_allclose(gt.matrix, pred.transport_matrix, rtol=RTOL, atol=ATOL)


class TestSolverOutput:
    def test_properties(self, x: ArrayLike, y: ArrayLike) -> None:
        solver = SinkhornSolver()

        out = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), xy=(x, y), epsilon=1e-1)
        a, b = out.a, out.b

        assert isinstance(a, jnp.ndarray)
        assert a.shape == (out.shape[0],)
        assert isinstance(b, jnp.ndarray)
        assert b.shape == (out.shape[1],)

        assert isinstance(out.converged, bool)
        assert isinstance(out.cost, float)
        assert out.cost >= 0
        assert out.shape == (x.shape[0], y.shape[0])

    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("rank", [-1, 5])
    def test_push(
        self,
        x: Geom_t,
        y: Geom_t,
        ab: Tuple[ArrayLike, ArrayLike],
        rank: int,
        batched: bool,
    ) -> None:
        a, _ = ab
        a, ndim = (a, a.shape[1]) if batched else (a[:, 0], None)
        solver = SinkhornSolver(rank=rank)

        out = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), xy=(x, y))
        p = out.push(a, scale_by_marginals=False)

        assert isinstance(out, BaseDiscreteSolverOutput)
        assert isinstance(p, jnp.ndarray)
        if batched:
            assert p.shape == (out.shape[1], ndim)
        else:
            assert p.shape == (out.shape[1],)

    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("solver_t", [GWSolver])
    def test_pull(
        self,
        x: ArrayLike,
        y: ArrayLike,
        xy: ArrayLike,
        ab: Tuple[ArrayLike, ArrayLike],
        solver_t: Type[OTSolver[O]],
        batched: bool,
    ) -> None:
        _, b = ab
        b, ndim = (b, b.shape[1]) if batched else (b[:, 0], None)
        xx, yy = xy
        solver = solver_t()
        out = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), x=x, y=y, xy=(xx, yy), alpha=0.5)
        p = out.pull(b, scale_by_marginals=False)

        assert isinstance(out, BaseDiscreteSolverOutput)
        assert isinstance(p, jnp.ndarray)
        if batched:
            assert p.shape == (out.shape[0], ndim)
        else:
            assert p.shape == (out.shape[0],)

    @pytest.mark.parametrize("batched", [False, True])
    @pytest.mark.parametrize("forward", [False, True])
    def test_scale_by_marginals(self, x: Geom_t, ab: Tuple[ArrayLike, ArrayLike], forward: bool, batched: bool) -> None:
        solver = SinkhornSolver()
        a, _ = ab
        z = a if batched else a[:, 0]

        out = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(x)) / len(x), xy=(x, x))
        p = (out.push if forward else out.pull)(z, scale_by_marginals=True)

        if batched:
            np.testing.assert_allclose(p.sum(axis=0), z.sum(axis=0))
        else:
            np.testing.assert_allclose(p.sum(), z.sum())

    @pytest.mark.parametrize("device", [None, "cpu", "cpu:0", "cpu:1", "explicit"])
    def test_to_device(self, x: Geom_t, device: Optional[Device_t]) -> None:
        # simple integration test
        solver = SinkhornSolver()
        if device == "explicit":
            device = jax.devices()[0]
            _ = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(x)) / len(x), xy=(x, x), device=device)
        elif device == "cpu:1":
            with pytest.raises(IndexError, match=r"Unable to fetch the device with `id=1`."):
                _ = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(x)) / len(x), xy=(x, x), device=device)
        else:
            _ = solver(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(x)) / len(x), xy=(x, x), device=device)

    def test_graph_output_transport_matrix(self) -> None:
        rng = np.random.default_rng(0)
        n, m = 7, 11
        w = np.abs(rng.normal(size=(n + m, n + m)))
        w = (w + w.T) / 2.0
        np.fill_diagonal(w, 0.0)
        xy = TaggedArray(data_src=w, tag=Tag.GRAPH, cost="geodesic")

        solver = SinkhornSolver(lse_mode=False)
        out = solver(a=jnp.ones(n) / n, b=jnp.ones(m) / m, xy=xy, epsilon=1.0)
        assert isinstance(out, GraphOTTOutput)
        assert out.shape == (n, m)

        tm = out.transport_matrix
        assert tm.shape == out.shape
        np.testing.assert_allclose(tm.sum(axis=1), out.a, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(tm.sum(axis=0), out.b, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(tm, out.push(jnp.eye(n), scale_by_marginals=False).T, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(tm, out.pull(jnp.eye(m), scale_by_marginals=False), rtol=RTOL, atol=ATOL)


class TestOutputPlotting(PlotTester, metaclass=PlotTesterMeta):
    def test_plot_costs(self, x: Geom_t, y: Geom_t):
        out = GWSolver()(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), x=x, y=y, alpha=1.0)
        out.plot_costs()

    def test_plot_costs_last(self, x: Geom_t, y: Geom_t):
        out = GWSolver(rank=2)(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), x=x, y=y, alpha=1.0)
        out.plot_costs(last=3)

    def test_plot_errors_sink(self, x: Geom_t, y: Geom_t):
        out = SinkhornSolver()(a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), xy=(x, y))
        out.plot_errors()

    def test_plot_errors_gw(self, x: Geom_t, y: Geom_t):
        out = GWSolver(store_inner_errors=True)(
            a=jnp.ones(len(x)) / len(x), b=jnp.ones(len(y)) / len(y), x=x, y=y, alpha=1.0
        )
        out.plot_errors()


def _online_pointcloud_available() -> bool:
    """Whether ott's online :class:`~ott.geometry.pointcloud.PointCloud` apply works with the installed jax.

    ott-jax up to and including 0.6.0 relies on ``jax.interpreters.batching.is_vmappable``, which jax
    removed in 0.9, breaking any online/batched apply. The rebatch tests are skipped where it is unavailable.
    """
    try:
        geom = PointCloud(jnp.zeros((2, 2)), jnp.zeros((2, 2)), epsilon=0.1, batch_size=1)
        Sinkhorn()(LinearProblem(geom))
        return True
    except Exception:  # noqa: BLE001
        return False


online_only = pytest.mark.skipif(
    not _online_pointcloud_available(),
    reason="online `PointCloud` apply unavailable (ott-jax/jax `is_vmappable` incompatibility)",
)


class TestSparsifyRows:
    """`sparsify` builds rows of `T` directly, instead of applying `T` to indicator columns."""

    FLAVOURS = [
        "sinkhorn",
        pytest.param("sinkhorn_online", marks=online_only),
        "sinkhorn_lrc",
        "sinkhorn_lr",
        "gw",
        "gw_lr",
        "fgw",
    ]

    @staticmethod
    def _output(flavour: str, scale_cost: Union[float, str] = 1.0, *, seed: int = 0) -> OTTOutput:
        rng = np.random.RandomState(seed)
        x, y = jnp.asarray(rng.randn(40, 4)), jnp.asarray(rng.randn(50, 4))
        kwargs = {"epsilon": 0.1, "scale_cost": scale_cost}
        if flavour == "sinkhorn":
            return OTTOutput(Sinkhorn()(LinearProblem(PointCloud(x, y, **kwargs))))
        if flavour == "sinkhorn_online":
            return OTTOutput(Sinkhorn()(LinearProblem(PointCloud(x, y, batch_size=8, **kwargs))))
        if flavour == "sinkhorn_lrc":  # full-rank Sinkhorn over a low-rank cost, cf. `cost_matrix_rank`
            return OTTOutput(Sinkhorn()(LinearProblem(PointCloud(x, y, **kwargs).to_LRCGeometry(rank=3))))
        if flavour == "sinkhorn_lr":
            return OTTOutput(LRSinkhorn(rank=3)(LinearProblem(PointCloud(x, y, **kwargs))))
        quad = QuadraticProblem(PointCloud(x, **kwargs), PointCloud(y, **kwargs))
        if flavour == "gw":
            return OTTOutput(GromovWasserstein(epsilon=0.1, linear_solver=Sinkhorn())(quad))
        if flavour == "gw_lr":
            return OTTOutput(LRGromovWasserstein(rank=3)(quad))
        if flavour == "fgw":
            fused = QuadraticProblem(
                PointCloud(x, **kwargs), PointCloud(y, **kwargs), geom_xy=PointCloud(x, y, **kwargs), fused_penalty=1.0
            )
            return OTTOutput(GromovWasserstein(epsilon=0.1, linear_solver=Sinkhorn())(fused))
        raise ValueError(f"Unknown flavour `{flavour}`.")

    @pytest.mark.parametrize("batch_size", [1, 8, 1024])
    @pytest.mark.parametrize("scale_cost", [1.0, "mean", "max_cost"])
    @pytest.mark.parametrize("flavour", FLAVOURS)
    def test_sparsify_matches_transport_matrix(
        self, flavour: str, scale_cost: Union[float, str], batch_size: int
    ) -> None:
        # guards the two traps: a `geom.subset`-derived `inv_scale_cost` (wrong under `scale_cost='mean'`)
        # and `GWOutput`'s `_rescale_factor`
        out = self._output(flavour, scale_cost)
        mso = out.sparsify(mode="mass", value=1.0, max_k=None, batch_size=batch_size)
        np.testing.assert_allclose(
            mso.transport_matrix.toarray(), np.asarray(out.transport_matrix), rtol=RTOL, atol=1e-6
        )

    @pytest.mark.parametrize("flavour", FLAVOURS)
    def test_sparsify_does_not_apply(self, flavour: str, monkeypatch) -> None:
        out = self._output(flavour)

        def _boom(*_args, **_kwargs):
            raise AssertionError("`sparsify` must not apply or materialize the transport matrix")

        monkeypatch.setattr(OTTOutput, "push", _boom)
        monkeypatch.setattr(OTTOutput, "pull", _boom)
        monkeypatch.setattr(OTTOutput, "transport_matrix", property(_boom))
        out.sparsify(mode="min_row", batch_size=4)

    @pytest.mark.parametrize("batch_size", [1, 8, 1024])
    @pytest.mark.parametrize("flavour", FLAVOURS)
    def test_sparsify_minrow_contract(self, flavour: str, batch_size: int) -> None:
        out = self._output(flavour, "mean")
        res = out.sparsify(mode="min_row", batch_size=batch_size).transport_matrix
        assert np.all(np.diff(res.indptr) >= 1)  # every row keeps at least one entry
        tmap = np.asarray(out.transport_matrix)
        np.testing.assert_allclose(
            res.toarray(), np.where(tmap >= tmap.max(axis=1).min(), tmap, 0.0), rtol=RTOL, atol=1e-6
        )

    @pytest.mark.parametrize("batch_size", [1, 8, 1024])
    @pytest.mark.parametrize("value", [0.5, 0.9, 1.0])
    @pytest.mark.parametrize("flavour", FLAVOURS)
    def test_mass_on_device_matches_host(self, flavour: str, value: float, batch_size: int) -> None:
        # with `max_k`, the entries are selected on the device; the host selection is the reference
        out = self._output(flavour, "mean")
        res = out.sparsify(mode="mass", value=value, max_k=7, batch_size=batch_size).transport_matrix
        expected = _mass_select_block(np.asarray(out.transport_matrix), value=value, max_k=7)
        np.testing.assert_array_equal(np.diff(res.indptr), np.diff(expected.indptr))
        for i in range(res.shape[0]):  # tied entries (e.g. of low-rank rows) may be kept at other columns
            np.testing.assert_allclose(np.sort(res[i].data), np.sort(expected[i].data), rtol=RTOL, atol=1e-6)

    def test_mass_on_device_massless_rows(self) -> None:
        rows = jnp.asarray(np.r_[np.zeros((1, 5)), np.arange(10.0).reshape(2, 5)], dtype=jnp.float32)
        res, n_empty = self._output("sinkhorn")._mass_select(rows, value=0.9, max_k=2)
        assert n_empty == 1
        np.testing.assert_array_equal(np.diff(res.indptr), [0, 2, 2])

    def test_rows_use_parent_scale_cost(self) -> None:
        # a `geom.subset`-based materializer re-derives `inv_scale_cost` from the subset and drifts here
        out = self._output("sinkhorn", "mean")
        rows = np.asarray(out._row_materializer()(np.arange(3)))
        np.testing.assert_allclose(rows, np.asarray(out.transport_matrix)[:3], rtol=RTOL, atol=1e-6)

    def test_gw_rescale_factor(self) -> None:
        out = self._output("gw")
        forced = OTTOutput(out._output.set(old_transport_mass=4.0 * float(out._output.linear_state.transport_mass)))
        np.testing.assert_allclose(float(forced._output._rescale_factor), 2.0, rtol=1e-5, atol=1e-5)
        mso = forced.sparsify(mode="mass", value=1.0, max_k=None, batch_size=8)
        np.testing.assert_allclose(
            mso.transport_matrix.toarray(), np.asarray(forced.transport_matrix), rtol=RTOL, atol=1e-6
        )
