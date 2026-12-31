// Keep shaping and line breaking in Typst. Search only for frame boundaries.
#let thread(parts, frames, balance: 0, partial: false, ends: (), offset: 0, style: it => it) = {
  let piece(a, b) = style(parts.slice(a, b).join([]))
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
      // If a paragraph would end with one isolated line, retain the
      // previous line with it. Measure at this frame's width, as a native
      // page break does. Never back up over another paragraph.
      if lo > start and lo < parts.len() and ends.len() > 0 and not ends.contains(offset + lo) {
        let stop = ends.find(n => n > offset + lo) - offset
        if stop <= parts.len() {
          let tail = piece(lo, stop)
          if measure(block(width: w, tail)).height == measure(tail, width: 10000pt).height {
            let filled = measure(block(width: w, piece(start, lo))).height
            let a = start
            let b = lo
            while a < b {
              let mid = calc.ceil((a+b)/2)
              if measure(block(width: w, piece(start, mid))).height < filled {
                a = mid
              } else { b = mid - 1 }
            }
            if a > start and not ends.any(n => n > offset + a and n < offset + lo) {
              lo = a
            }
          }
        }
      }
      cuts.push(lo)
      start = lo
    }
    cuts
  }
  let cuts = fill(0, frames, 1)
  assert(partial or cuts.last() == parts.len(), message: "stream overflow")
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
  if partial { (result, start) } else { result }
}

// Keep the full editable run in the source. Recompute break opportunities
// after an edit without assigning any glyph a position or a source line.
#let opportunities(s, style) = {
  let atoms = s.matches(regex("[“‘（《「]*(?:[A-Za-z0-9]+|.)[，。；：？！、”’）》」,.!?]* *")).map(m => m.text)
  assert(atoms.join("") == s, message: "unsupported inline control character")
  // A literal trailing space can add a spurious line to a measured
  // prefix. Let Typst discard the break space when a frame ends here.
  atoms.map(a => style(if a.ends-with(" ") {
    text(a.slice(0,-1)) + [ ]
  } else { text(a) }))
}

#let paragraph-start(parts) = {
  (parbreak() + parts.first(),) + parts.slice(1)
}
