import functools
from typing import Any, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from ott.geometry import geometry, low_rank, pointcloud
from ott.solvers.linear import sinkhorn, sinkhorn_lr
from ott.solvers.quadratic import gromov_wasserstein, gromov_wasserstein_lr

import matplotlib as mpl
import matplotlib.pyplot as plt

from moscot._types import ArrayLike, Device_t
from moscot.base.output import (
    BaseDiscreteSolverOutput,
    RowMaterializer,
)

__all__ = ["OTTOutput", "GraphOTTOutput"]


def _rows_from_potentials(f: jnp.ndarray, g: jnp.ndarray, geom: Any) -> Optional[RowMaterializer]:
    r"""Rows of :math:`\exp((f_i + g_j - C_{ij}) / \varepsilon)`, as :mod:`ott` computes the full matrix.

    The parent geometry's resolved :attr:`epsilon` and :attr:`inv_scale_cost` are captured once:
    :meth:`~ott.geometry.geometry.Geometry.subset` carries ``scale_cost``/``relative_epsilon`` as
    unevaluated strings, so a subset geometry would silently re-derive both from the subset.

    Returns :obj:`None` if the geometry cannot produce a row block without materializing everything,
    in which case the caller falls back to pushing indicator columns.
    """
    eps = geom.epsilon
    if isinstance(geom, pointcloud.PointCloud):
        x, y, cost_fn, inv_scale = geom.x, geom.y, geom.cost_fn, geom.inv_scale_cost

        def cost_rows(ixs: np.ndarray) -> jnp.ndarray:
            return cost_fn.all_pairs(x[ixs], y) * inv_scale

    elif isinstance(geom, low_rank.LRCGeometry):
        # `subset` is silently wrong here (it slices the two factors as if they were cost/kernel)
        cost_1, cost_2, bias = geom.cost_1, geom.cost_2, geom.bias

        def cost_rows(ixs: np.ndarray) -> jnp.ndarray:
            return cost_1[ixs] @ cost_2.T + bias

    elif type(geom) is geometry.Geometry:  # dense cost; hoisted out of the block loop
        cost = geom.cost_matrix

        def cost_rows(ixs: np.ndarray) -> jnp.ndarray:
            return cost[ixs]

    else:  # e.g. `Geodesic`, whose cost is never materialized
        return None

    def rows(ixs: np.ndarray) -> jnp.ndarray:
        return jnp.exp((f[ixs][:, None] + g[None, :] - cost_rows(ixs)) / eps)

    return rows


def _ott_row_materializer(out: Any) -> Optional[RowMaterializer]:
    """Materialize rows of an :mod:`ott` output's transport matrix, or :obj:`None` if unsupported."""
    if isinstance(out, (sinkhorn_lr.LRSinkhornOutput, gromov_wasserstein_lr.LRGWOutput)):
        # `T = Q diag(1 / g) R^T`, as in `ott`'s `matrix`; never touches a geometry, which matters
        # because `LRGWOutput.geom` re-linearizes on every access
        qg, r = out.q * (1.0 / out.g), out.r

        def rows(ixs: np.ndarray) -> jnp.ndarray:
            return qg[ixs] @ r.T

        return rows
    if isinstance(out, sinkhorn.SinkhornOutput):
        return _rows_from_potentials(out.f, out.g, out.geom)
    if isinstance(out, gromov_wasserstein.GWOutput):
        inner = _ott_row_materializer(out.linear_state)
        if inner is None:
            return None
        scale = out._rescale_factor  # `GWOutput.matrix`/`apply` rescale the linearization; so must we

        def rows(ixs: np.ndarray) -> jnp.ndarray:
            return scale * inner(ixs)

        return rows
    return None


def _mass_select_row(row: jnp.ndarray, *, value: float, k: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Select ``mode = 'mass'`` entries of one row: its ``k`` largest entries and how many to keep."""
    vals, idx = jax.lax.top_k(row, k)
    total = row.sum()
    target = jnp.inf if value >= 1.0 else value * total
    n_keep = jnp.minimum((jnp.cumsum(vals) < target).sum() + 1, k)
    return vals, idx, jnp.where(row.max() > 0.0, n_keep, 0)  # massless rows keep nothing


@functools.partial(jax.jit, static_argnames=("value", "k"))
def _mass_select_rows(rows: jnp.ndarray, *, value: float, k: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    # `top_k` over a whole block of long rows needs several times the block's memory; 256 rows at a
    # time do not (and run ~3x faster on a 2048 x 92,507 block on an RTX 4090)
    return jax.lax.map(functools.partial(_mass_select_row, value=value, k=k), rows, batch_size=256)


class OTTOutput(BaseDiscreteSolverOutput):
    """Output of various :term:`OT` problems.

    Parameters
    ----------
    output
        Output of the :mod:`ott` backend.
    """

    _NOT_COMPUTED = -1.0  # sentinel value used in `ott`

    def __init__(
        self,
        output: Union[
            sinkhorn.SinkhornOutput,
            sinkhorn_lr.LRSinkhornOutput,
            gromov_wasserstein.GWOutput,
            gromov_wasserstein_lr.LRGWOutput,
        ],
    ):
        super().__init__()
        self._output = output
        self._costs = None if isinstance(output, sinkhorn.SinkhornOutput) else output.costs
        self._errors = output.errors

    def plot_costs(
        self,
        last: Optional[int] = None,
        title: Optional[str] = None,
        return_fig: bool = False,
        ax: Optional[mpl.axes.Axes] = None,
        figsize: Optional[Tuple[float, float]] = None,
        dpi: Optional[int] = None,
        save: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[mpl.figure.Figure]:
        """Plot regularized :term:`OT` costs during the iterations.

        Parameters
        ----------
        last
            How many of the last steps of the algorithm to plot. If :obj:`None`, plot the full curve.
        title
            Title of the plot. If :obj:`None`, it is determined automatically.
        return_fig
            Whether to return the figure.
        ax
            Axes on which to plot.
        figsize
            Size of the figure.
        dpi
            Dots per inch.
        save
            Path where to save the figure.
        kwargs
            Keyword arguments for :meth:`matplotlib.axes.Axes.plot`.

        Returns
        -------
        If ``return_fig = True``, return the figure.
        """
        if self._costs is None:
            raise RuntimeError("No costs to plot.")

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi) if ax is None else (ax.get_figure(), ax)
        self._plot_lines(ax, np.asarray(self._costs), last=last, y_label="cost", title=title, **kwargs)

        if save is not None:
            fig.savefig(save)
        return fig if return_fig else None

    def plot_errors(
        self,
        last: Optional[int] = None,
        title: Optional[str] = None,
        outer_iteration: int = -1,
        return_fig: bool = False,
        figsize: Optional[Tuple[float, float]] = None,
        dpi: Optional[int] = None,
        save: Optional[str] = None,
        ax: Optional[mpl.axes.Axes] = None,
        **kwargs: Any,
    ) -> Optional[mpl.figure.Figure]:
        """Plot errors along iterations.

        Parameters
        ----------
        last
            Number of errors corresponding at the ``last`` steps of the algorithm to plot. If :obj:`None`,
            plot the full curve.
        title
            Title of the plot. If :obj:`None`, it is determined automatically.
        outer_iteration
            Which outermost iteration's errors to plot.
            Only used when this is the solution to the :term:`quadratic problem`.
        return_fig
            Whether to return the figure.
        ax
            Axes on which to plot.
        figsize
            Size of the figure.
        dpi
            Dots per inch.
        save
            Path where to save the figure.
        kwargs
            Keyword arguments for :meth:`matplotlib.axes.Axes.plot`.

        Returns
        -------
        If ``return_fig = True``, return the figure.
        """
        if self._errors is None:
            raise RuntimeError("No errors to plot.")

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi) if ax is None else (ax.get_figure(), ax)
        errors = np.asarray(self._errors)
        errors = errors[np.where(errors != self._NOT_COMPUTED)[0]]

        if not self.is_linear:  # handle Gromov's inner iterations
            if self._errors.ndim != 2:
                raise ValueError(f"Expected `errors` to be 2 dimensional array, found `{self._errors.ndim}`.")
            # convert to numpy because of how JAX handles indexing
            errors = errors[outer_iteration]

        self._plot_lines(ax, errors, last=last, y_label="error", title=title, **kwargs)

        if save is not None:
            fig.savefig(save)
        return fig if return_fig else None

    def _plot_lines(
        self,
        ax: mpl.axes.Axes,
        values: ArrayLike,
        last: Optional[int] = None,
        y_label: Optional[str] = None,
        title: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if values.ndim != 1:
            raise ValueError(f"Expected array to be 1 dimensional, found `{values.ndim}`.")
        values = values[values != self._NOT_COMPUTED]
        ixs = np.arange(len(values))
        if last is not None:
            values = values[-last:]
            ixs = ixs[-last:]

        ax.plot(ixs, values, **kwargs)
        ax.set_xlabel("iteration (logged)")
        ax.set_ylabel(y_label)
        ax.set_title(title if title is not None else "converged" if self.converged else "not converged")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))

    def _apply(self, x: ArrayLike, *, forward: bool) -> ArrayLike:
        if x.ndim == 1:
            return self._output.apply(x, axis=1 - forward)
        return self._output.apply(
            x.T,
            axis=1 - forward,
        ).T  # convert to batch first

    def _apply_forward(self, x: ArrayLike) -> ArrayLike:
        return self._apply(x, forward=True)

    @property
    def shape(self) -> Tuple[int, int]:  # noqa: D102
        if isinstance(self._output, sinkhorn.SinkhornOutput):
            return self._output.f.shape[0], self._output.g.shape[0]
        return self._output.geom.shape

    @property
    def transport_matrix(self) -> ArrayLike:  # noqa: D102
        return self._output.matrix

    def _row_materializer(self) -> RowMaterializer:  # noqa: D102
        materialize = _ott_row_materializer(self._output)
        return super()._row_materializer() if materialize is None else materialize

    def _mass_select(self, rows: ArrayLike, *, value: float, max_k: Optional[int]) -> Tuple[sp.csr_matrix, int]:
        # select on the device holding the rows; only `[b, max_k]` crosses to the host, not `[b, m]`
        if max_k is None or not isinstance(rows, jax.Array):
            return super()._mass_select(rows, value=value, max_k=max_k)
        b, m = rows.shape
        k = min(max_k, m)
        vals, idx, n_keep = (np.asarray(x) for x in _mass_select_rows(rows, value=value, k=k))
        keep = np.arange(k)[None, :] < n_keep[:, None]
        row_ix = np.broadcast_to(np.arange(b)[:, None], keep.shape)
        out = sp.csr_matrix((vals[keep], (row_ix[keep], idx[keep])), shape=(b, m))
        out.eliminate_zeros()
        out.sort_indices()
        return out, int((n_keep == 0).sum())

    @property
    def is_linear(self) -> bool:  # noqa: D102
        return isinstance(self._output, (sinkhorn.SinkhornOutput, sinkhorn_lr.LRSinkhornOutput))

    def to(self, device: Optional[Device_t] = None) -> "OTTOutput":  # noqa: D102
        if device is None:
            return OTTOutput(jax.device_put(self._output, device=device))

        if isinstance(device, str) and ":" in device:
            device, ix = device.split(":")
            idx = int(ix)
        else:
            idx = 0

        if not isinstance(device, jax.Device):
            try:
                device = jax.devices(device)[idx]
            except IndexError:
                raise IndexError(f"Unable to fetch the device with `id={idx}`.") from None

        return OTTOutput(jax.device_put(self._output, device))

    @property
    def cost(self) -> float:  # noqa: D102
        return float(self._output.reg_ot_cost if self.is_linear else self._output.reg_gw_cost)

    @property
    def converged(self) -> bool:  # noqa: D102
        return bool(self._output.converged)

    @property
    def potentials(self) -> Optional[Tuple[ArrayLike, ArrayLike]]:  # noqa: D102
        if isinstance(self._output, sinkhorn.SinkhornOutput):
            return self._output.f, self._output.g
        return None

    @property
    def rank(self) -> int:  # noqa: D102
        output = self._output.linear_state if isinstance(self._output, gromov_wasserstein.GWOutput) else self._output
        return (
            len(output.g)
            if isinstance(output, (sinkhorn_lr.LRSinkhornOutput, gromov_wasserstein_lr.LRGWOutput))
            else -1
        )

    def _ones(self, n: int) -> ArrayLike:  # noqa: D102
        return jnp.ones((n,))


class GraphOTTOutput(OTTOutput):
    """Output of :term:`OT` problems with a graph geometry in the linear term.

    Parameters
    ----------
    output
        Output of the :mod:`ott` backend.
    shape
        Shape of the problem.
    """

    def __init__(
        self,
        output: Union[
            sinkhorn.SinkhornOutput,
            sinkhorn_lr.LRSinkhornOutput,
            gromov_wasserstein.GWOutput,
            gromov_wasserstein_lr.LRGWOutput,
        ],
        shape: Tuple[int, int],
    ):
        super().__init__(output)
        self._shape = shape

    @property
    def shape(self) -> Tuple[int, int]:  # noqa: D102
        return self._shape

    @property
    def transport_matrix(self) -> ArrayLike:  # noqa: D102
        return self._output.matrix[: self.shape[0], self.shape[0] :]

    def _expand_data(self, x: jnp.ndarray, forward: bool) -> jnp.ndarray:
        if forward:
            shape = (self.shape[1],) if x.ndim == 1 else (self.shape[1], x.shape[1])
            return jnp.concatenate((x, jnp.zeros(shape)))
        shape = (self.shape[0],) if x.ndim == 1 else (self.shape[0], x.shape[1])
        return jnp.concatenate((jnp.zeros(shape), x))

    def _apply(self, x: ArrayLike, *, forward: bool) -> ArrayLike:
        x_expanded = self._expand_data(x, forward=forward)
        # ott-jax only supports lse_mode=False with graph geometry
        res = self._output.apply(x_expanded.T, axis=1 - forward, lse_mode=False).T
        return res[len(x) :] if forward else res[: -len(x)]

    def _row_materializer(self) -> RowMaterializer:
        """Materialize rows by pushing indicator columns.

        :attr:`shape` is a sub-block of the expanded ``[n + m, n + m]`` graph problem, so the wrapped
        output's potentials do not index this output's rows. Pushing is cheap here anyway: applying a
        (sparse) graph kernel costs ``nnz`` per column, not ``n * m``.
        """
        return BaseDiscreteSolverOutput._row_materializer(self)

    def to(self, device: Optional[Device_t] = None) -> "GraphOTTOutput":  # noqa: D102
        if device is None:
            return GraphOTTOutput(jax.device_put(self._output, device=device), shape=self.shape)

        if isinstance(device, str) and ":" in device:
            device, ix = device.split(":")
            idx = int(ix)
        else:
            idx = 0

        if not isinstance(device, jax.Device):
            try:
                device = jax.devices(device)[idx]
            except IndexError:
                raise IndexError(f"Unable to fetch the device with `id={idx}`.") from None

        return GraphOTTOutput(jax.device_put(self._output, device), shape=self.shape)
