"""Tools for probing what the calorie estimator responds to.

    occlusion_map   which parts of the photo carry the calories: hide one
                    patch at a time and record how far the estimate drops
    zoom            counterfactual portion-size change: the same food drawn
                    larger or smaller on the same table
    overlay         draw an occlusion map on top of the photo

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.
"""
import numpy as np
from PIL import Image


def table_colour(img):
    """Median colour of the photo border, used as the 'empty table' fill."""
    a = np.asarray(img)
    border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3),
                             a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(border, 0))


def occlusion_map(estimator, img, grid=(6, 8), target=0):
    """Drop in the estimate (kcal by default) when each grid cell is hidden.

    img must already be prepared (4:3). Returns an array of shape `grid`;
    large positive values mark regions the estimate depends on.
    """
    fill = table_colour(img)
    w, h = img.size
    ch, cw = h / grid[0], w / grid[1]
    variants = [img]
    for r in range(grid[0]):
        for c in range(grid[1]):
            v = img.copy()
            v.paste(fill, (int(c * cw), int(r * ch), int((c + 1) * cw), int((r + 1) * ch)))
            variants.append(v)
    p, _ = estimator.estimate(variants)
    return (p[0, target] - p[1:, target]).reshape(grid)


def overlay(img, heat):
    """Blend an occlusion map (red = matters most) over the photo."""
    h = np.clip(heat, 0, None)
    h = h / (h.max() + 1e-8)
    big = np.asarray(Image.fromarray((h * 255).astype(np.uint8)).resize(img.size,
                                                                        Image.BICUBIC)) / 255
    a = np.asarray(img).astype(np.float32)
    red = np.zeros_like(a)
    red[..., 0] = 255
    alpha = (0.6 * big)[..., None]
    return Image.fromarray((a * (1 - alpha) + red * alpha).astype(np.uint8))


def zoom(img, factor):
    """Redraw the photo with its content scaled by `factor` about the centre.

    factor > 1 crops in (food looks bigger); factor < 1 shrinks the photo and
    pads with the table colour (food looks smaller).
    """
    w, h = img.size
    nw, nh = int(round(w * factor)), int(round(h * factor))
    scaled = img.resize((nw, nh), Image.BICUBIC)
    out = Image.new("RGB", (w, h), table_colour(img))
    out.paste(scaled, ((w - nw) // 2, (h - nh) // 2))
    return out
