"""
Shared significance encoding of the sex x cell type dot plots (Fig. 3B, Fig. 3D, SI module scores and GREAT): significant after the
stated correction = solid marker; significant only before it = hatched marker; tested but not significant = light grey dot without
outline, on the same size scale as the significant markers (|t|, overlap or hits), so an empty cell never stands for a test (2026-12-05,
user: n.s. dots still scale with the test magnitude). sig_legend() draws the matching key.
"""
from matplotlib.legend_handler import HandlerPathCollection


class _Hatched(HandlerPathCollection):
    """Legend handler: the handle's marker plus a white-hatched copy on top (the default handler drops hatches)."""
    def create_artists(self, legend, orig_handle, *args, **kw):
        base = super().create_artists(legend, orig_handle, *args, **kw)
        over = super().create_artists(legend, orig_handle, *args, **kw)
        for a in over:
            a.set_facecolor('none'); a.set_edgecolor('white'); a.set_linewidth(0); a.set_hatch(HATCH)
        return list(base) + list(over)


HATCH = '//////////'
NS = dict(color='#c8c8c8', linewidths=0, zorder=2)          # tested, not significant (size = same scale as significant markers)
KEY_FILL = '#9a9a9a'                                           # neutral fill of the key markers


def ns_dot(ax, x, y, s):
    ax.scatter(x, y, s=s, **NS)


def sig_legend(fig_or_ax, solid, hatched, ns='n.s.', size=40, **kw):
    """Legend with three entries: solid / hatched / tiny dot. kw go to legend() (loc, bbox_to_anchor, fontsize, ...)."""
    import matplotlib.pyplot as plt
    tmp = plt.figure()
    a = tmp.add_subplot()
    base = a.scatter([], [], s=size, c=KEY_FILL, edgecolors='#202020', linewidths=0.5)
    base2 = a.scatter([], [], s=size, c=KEY_FILL, edgecolors='#202020', linewidths=0.5)
    dot = a.scatter([], [], s=size, **{k: v for k, v in NS.items() if k != 'zorder'})
    plt.close(tmp)
    opts = dict(frameon=False, fontsize=5.5, handletextpad=0.3, labelspacing=0.5, borderaxespad=0.0)
    opts.update(kw)
    return fig_or_ax.legend([base, base2, dot], [solid, hatched, ns], handler_map={base2: _Hatched()}, **opts)
