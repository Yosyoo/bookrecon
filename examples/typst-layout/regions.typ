// Two independent regions share a band. The taller cell determines its height.
#let pair(a, b, widths: (2fr, 1fr), gap: 14pt) = grid(
  columns: widths, column-gutter: gap, align: top, a, b,
)

// Simplified Chinese plain prose only. Keep common punctuation and Latin words attached.
// Shape is a list of exclusions in horizontal bands, not a list of source lines.
#let tokens(s) = s.matches(regex("[“‘（《「『【]*([A-Za-z0-9]+|.)[，。；：？！、”’）》」』】…]*")).map(m => m.text)

#let take-fit(parts, w, h) = {
  let lo = 0
  let hi = parts.len()
  while lo < hi {
    let mid = calc.ceil((lo + hi) / 2)
    let fragment = parts.slice(0, mid).join()
    if measure(block(width: w, text(fragment))).height <= h + 0.01pt {
      lo = mid
    } else {
      hi = mid - 1
    }
  }
  lo
}

// A single input stream, a single exclusion on one side, no clipping.
// inset(lo, hi) returns reserved width across a band, relative to the top of the art.
// Reserve full band heights, including the final baseline's clearance.
#let flow-beside(prose, art, height, inset, side: right, gap: 9pt, bands: 6) = layout(size => {
  assert(side == left or side == right)
  assert(bands > 0 and height > 0pt and gap >= 0pt)
  let parts = tokens(prose)
  assert(parts.join() == prose, message: "Expected a single plain paragraph")
  let one = measure([文]).height
  let pitch = measure([文\ 文]).height - one
  let n = calc.ceil((height + 2 * gap) / pitch)
  let count = calc.min(n, bands)
  let top-pad = (n * pitch - height) / 2
  let items = ()
  for k in range(count) {
    let start = calc.round(n * k / count)
    let rows = calc.round(n * (k + 1) / count) - start
    let step = rows * pitch
    let lo = start * pitch - top-pad
    let w = size.width - inset(lo - (pitch - one), lo + step) - gap
    assert(w > (3em).to-absolute(), message: "Insufficient space beside figure")
    let end = take-fit(parts, w, (rows - 1) * pitch + one)
    let run = parts.slice(0, end).join()
    parts = parts.slice(end)
    let band = block(width: w, height: step, above: 0pt, below: 0pt, text(run))
    items.push(if side == right { band } else { align(right, band) })
  }
  block(width: 100%, above: 0pt, below: 0pt, breakable: false, {
    place(top + side, dy: top-pad, art)
    stack(dir: ttb, spacing: 0pt, ..items)
  })
  if parts.len() > 0 {
    block(width: 100%, above: 0pt, below: 0pt, text(parts.join()))
  }
})

// Conservative width of an edge-aligned circular exclusion within each band.
#let around-disc(prose, art, diameter: 132pt, side: right, gap: 9pt) = {
  let r = diameter / 2
  let inset(lo, hi) = {
    let d = calc.max(0pt, lo - r, r - hi)
    r * (1 + calc.sqrt(calc.max(0, 1 - (d / r) * (d / r))))
  }
  flow-beside(prose, art, diameter, inset, side: side, gap: gap, bands: 7)
}

// Edge envelope as a piecewise-linear sequence of (vertical offset, depth)
// measured in pt from the chosen page edge. Each band uses the maximum
// across the clipped segments, including vertices inside the band.
#let around-profile(prose, art, profile, side: right, gap: 9pt) = {
  assert(profile.len() >= 2 and profile.first().first() == 0pt)
  let inset(lo, hi) = {
    let depth = 0pt
    for (a,b) in profile.slice(0,-1).zip(profile.slice(1)) {
      let (y0, x0) = a
      let (y1, x1) = b
      assert(y1 > y0 and x0 >= 0pt and x1 >= 0pt)
      if y1 >= lo and y0 <= hi {
        let x(y) = x0 + (x1 - x0) * ((y - y0) / (y1 - y0))
        depth = calc.max(depth, x(calc.max(lo,y0)), x(calc.min(hi,y1)))
      }
    }
    depth
  }
  flow-beside(prose, art, profile.last().first(), inset, side: side, gap: gap, bands: profile.len()+1)
}
