// Keep shaping and line breaking in Typst. Search only for frame boundaries.
#let thread(parts, frames, balance: 0) = {
  let piece(a, b) = parts.slice(a, b).join([])
  let fill(start, slots, ratio) = {
    let cuts = ()
    for (id, w, h) in slots {
      let lo = start
      let hi = parts.len()
      while lo < hi {
        let mid = calc.ceil((lo + hi) / 2)
        if measure(block(width: w, piece(start, mid))).height <= h * ratio {
          lo = mid
        } else {
          hi = mid - 1
        }
      }
      cuts.push(lo)
      start = lo
    }
    cuts
  }
  let cuts = fill(0, frames, 1)
  assert(cuts.last() == parts.len(), message: "stream overflow")
  // Balance only the explicitly requested terminal band. Keep the last
  // witnessed feasible partition even if breaking is not monotone.
  if balance > 1 {
    let k = frames.len() - balance
    let start = if k == 0 { 0 } else { cuts.at(k - 1) }
    let lo = 0
    let hi = 1
    while (hi - lo) * frames.last().last() > 1pt {
      let mid = (lo + hi) / 2
      let trial = fill(start, frames.slice(k), mid)
      if trial.last() == parts.len() {
        hi = mid
        cuts = cuts.slice(0, k) + trial
      } else {
        lo = mid
      }
    }
  }
  let result = (:)
  let start = 0
  for (slot, end) in frames.zip(cuts) {
    result.insert(slot.first(), piece(start, end))
    start = end
  }
  result
}

// Keep the full editable run in the source. Recompute break opportunities
// after an edit without assigning any glyph a position or a source line.
#let opportunities(s, style) = {
  let atoms = s.matches(regex("[“‘（《「]*(?:[A-Za-z0-9]+|.)[，。；：？！、”’）》」,.!?]* *")).map(m => m.text)
  assert(atoms.join("") == s, message: "unsupported inline control character")
  atoms.map(a => style(text(a)))
}

#let paragraph-start(parts) = {
  (parbreak() + parts.first(),) + parts.slice(1)
}
