"""Small plotting helpers shared by supplementary figures."""


def mark_scatter(collection):
    """Tag a scatter collection and return it for concise plotting code."""
    collection.set_gid("data_marker")
    return collection


def statistics_text(axis, x, y, text, **kwargs):
    """Add statistics text in axes coordinates."""
    return axis.text(x, y, text, transform=axis.transAxes, **kwargs)
