// Two independent regions share a band. The taller cell determines its height.
#let pair(a, b, widths: (2fr, 1fr), gap: 14pt) = grid(
  columns: widths, column-gutter: gap, align: top, a, b,
)

#import "../../src/bookrecon/typst_engine/flow.typ": flow-beside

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
